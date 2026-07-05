import numpy as np
import jax
import jax.numpy as jnp

from QP import solve_QP

def SNN_euler_step(LIF_neurons, I_feedforward, dt, params, connectivity, delay=False, V_min = -1e5):
    """
    Compute a forward step of the SNN of LIF neurons.
    Inputs:
        LIF_neurons (array) Matrix with membrane potential and spike state (0/1) of all neurons
        I_feedforward (array) Feedforward input current, which is the sum of the current given by input x and the background current
        dt (float) Timestep
        params (tuple) Contains relevant neuron parameters: (leak, T)
        connectivity (array) Connectivity matrix of SNN neurons (including self-connections)
        delay (boolean) Whether to add synaptic delays. Delays are implemented by enabling all neurons to spike at the same timepoint
    Return:
        next_state_SNN (array) Matrix with membrane potential and spike state (0/1) of all neurons for next timestep
    """

    # Retrieve spikes of previous timestep
    spikes = LIF_neurons[:,1]

    # Derive recurrent currents based on connectivity
    I_recurrent = connectivity@spikes

    I_total = I_feedforward + I_recurrent

    leak, thresholds = params

    # Retrieve old membrane voltages
    V_ms = LIF_neurons[:, 0]

    # Update voltages and spikes
    new_V = jnp.clip(V_ms + dt * (-leak * V_ms + I_total), V_min, 1000)
    #new_V = new_V, a_min = -1000, a_max=1000)
    
    new_s = (new_V >= thresholds).astype(jnp.float32)

    next_state_SNN = jnp.stack([new_V, new_s], axis=1)

    def no_mask(state):
        return state
        
    def mask(state):
        # If no synaptic delays, we let only 1 neuron spike per timestep (namely the one furthest above threshold)
        spike_priority = new_s * (new_V - thresholds)
        active_neuron = jnp.argmax(spike_priority)

        spike_mask = jnp.zeros_like(new_s).at[active_neuron].set(1.0)
        state = state.at[:, 1].set(spike_mask*new_s)
        return state
    
    return jax.lax.cond(delay, no_mask, mask, next_state_SNN)


def run_SNN_x_range(xmin, xmax, F, G, W, T, qy, qz, nT, dt, pre_nT=5000, end_nT=500, lambda_=1, connectivity_strength=1, V_min=-1e5, delay=False):
    params = [lambda_, T[:,0]]

    # SNN parameters
    N = len(F) # nr of neurons
    K = F.shape[1] # input dimensionality
    M = G.shape[1] # y dimensionality
    O = W.shape[1] # z dimensionality

    # Create a network of connected LIF neurons starting at given membrane potential
    V_0 = T-0.5
    
    init_LIF_neurons = np.append(V_0, np.zeros([N,1]),axis=1) # shape: [Nr of neurons, 2]

    D = connectivity_strength*(np.append(G,W, axis=1)).T

    connectivity = -(np.append(G,W, axis=1))@D

    # Time parameters
    t_sim = dt*nT
    t_range = np.linspace(0, t_sim, nT) 
    
    b = np.append(qy, qz)

    t_sim = dt*nT
    t_range = np.linspace(0, t_sim, pre_nT+nT+end_nT) 
    
    ff_input = np.linspace(xmin, xmax, nT).reshape([-1,1])
    ff_input = np.append(np.full(pre_nT, xmin), ff_input)
    ff_input = np.append(ff_input,np.full(end_nT, xmax)).reshape([-1,1])

    # Manually compute derivative of input
    derivative = lambda previous, val : (val, val-previous)
    d_input = jax.lax.scan(derivative, init=ff_input[0], xs=ff_input)[1]

    # Background current
    I_bg = (G@qy+W@qz).reshape(-1, 1)
    
    # Total feedforward current
    I_feedforward = (F@(lambda_*ff_input+d_input).T+I_bg).T

    # Simulate SNN
    V_m = np.zeros([N,len(t_range)])
    s = np.zeros([N,len(t_range)])
    state = init_LIF_neurons   

    connectivity_scaled = connectivity*(1/dt)

    def SNN_euler_step_scan(state, I_ff_t):
        next_state = SNN_euler_step(
            state,
            I_ff_t,
            dt,
            params,
            connectivity_scaled,
            delay=delay,
            V_min=V_min
        )
    
        return next_state, next_state

    final_state, all_states = jax.lax.scan(SNN_euler_step_scan, init=state, xs=I_feedforward)

    V_m = all_states[:,:,0]
    s = all_states[:,:,1]
    
    return V_m, s, t_range, connectivity, D

def run_SNN_x_static(x, F, G, W, T, qy, qz, nT, dt, lambda_=1, connectivity_strength=1, delay=False):
    params = [lambda_, T[:,0], delay]

    # SNN parameters
    N = len(F) # nr of neurons
    K = F.shape[1] # input dimensionality
    M = G.shape[1] # y dimensionality
    O = W.shape[1] # z dimensionality

    # Create a network of connected LIF neurons starting at given membrane potential
    V_0 = T-0.5
    
    init_LIF_neurons = np.append(V_0, np.zeros([N,1]),axis=1) # shape: [Nr of neurons, 2]
    
    r_init = np.array(solve_QP(x, F, G, W, T[:,0], qy, qz, lambda_)[0])

    D = connectivity_strength*(np.append(G,W, axis=1)).T
    D_scaled=D*(1/dt)

    connectivity = -(np.append(G,W, axis=1))@D

    # Time parameters
    t_sim = dt*nT
    t_range = np.linspace(0, t_sim, nT) 

    b = np.append(qy, qz)

    t_sim = dt*nT
    t_range = np.linspace(0, t_sim, nT) 

    ff_input = np.repeat(x[np.newaxis,:], nT, axis=0)

    # Manually compute derivative of input
    derivative = lambda previous, val : (val, val-previous)
    d_input = jax.lax.scan(derivative, init=ff_input[0], xs=ff_input)[1]

    # Background current
    I_bg = (G@qy+W@qz).reshape(-1, 1)
    
    # Total feedforward current
    I_feedforward = (F@(lambda_*ff_input+d_input).T+I_bg).T


    # Simulate SNN
    V_m = np.zeros([N,len(t_range)])
    s = np.zeros([N,len(t_range)])
    state = init_LIF_neurons 

    state = (init_LIF_neurons, r_init)

    readout_step = lambda readout, leak, b, D, dt, s : readout + dt*(-leak*readout-b+D_scaled@s)

    connectivity_scaled = connectivity*(1/dt)

    def SNN_euler_step_scan(state, I_ff_t):
        LIF_params = params[:2]
        delay = params[2]
        
        LIF_neurons, readout = state 
        next_LIF_neurons = SNN_euler_step(
            LIF_neurons,
            I_ff_t,
            dt,
            LIF_params,
            connectivity_scaled,
            delay=delay
        )

        next_r = readout_step(readout, lambda_, b, D, dt, next_LIF_neurons[:,1])
        
        next_state=(next_LIF_neurons, next_r)
    
        return next_state, next_state

    final_state, all_states = jax.lax.scan(SNN_euler_step_scan, init=state, xs=I_feedforward)

    LIF_activity, readouts = all_states
    
    V_m = LIF_activity[:,:,0]
    s = LIF_activity[:,:,1]

    # Compute the solution of the input at the final timestep (where the 4th boundary is lowered)
    solution, _ = solve_QP(np.array(ff_input[-1]).astype('double'), 
                                     np.array(F).astype('double'), 
                                     np.array(G).astype('double'), 
                                     np.array(W).astype('double'), 
                                     np.array(T[:,0]).astype('double'),
                                     np.array(qy).astype('double'), 
                                     np.array(qz).astype('double'),
                                     lambda_)

    
    
    return V_m, s, t_range, connectivity, D, solution, readouts

def SNN_learning_update(x, F, G, W, T, qy, qz, nT, dt, y_target, lr_F, lr_G, lr_T, threshold_drift, lambda_=1, connectivity_strength=1, delay=False):
    """
    Applies a learning step of one pair (x, y_target).
    """
    params = [lambda_, delay, x, y_target, lr_F, lr_G, lr_T, threshold_drift, W, connectivity_strength]

    # Time index at which learning starts (gives time for the readout to converge)
    learning_buffer = int(3*nT/4)

    # SNN parameters
    N = len(F) # nr of neurons
    K = F.shape[1] # input dimensionality
    M = G.shape[1] # y dimensionality
    O = W.shape[1] # z dimensionality
    b = np.append(qy, qz)

    # Create a network of connected LIF neurons 
    V_0 = T-0.5
    init_LIF_neurons = np.append(V_0, np.zeros([N,1]),axis=1) # shape: [Nr of neurons, 2]
    r_init = np.zeros(M+O)
    time_idx = 0

    # Connectivity parameters
    D = connectivity_strength*(np.append(G,W, axis=1)).T
    D_scaled=D*(1/dt)
    connectivity = -(np.append(G,W, axis=1))@D
    connectivity_scaled = connectivity*(1/dt)

    # Time parameters
    t_sim = dt*nT
    t_range = np.linspace(0, t_sim, nT) 

    ff_input = np.repeat(x[np.newaxis,:], nT, axis=0)

    # Manually compute derivative of input
    derivative = lambda previous, val : (val, val-previous)
    d_input = jax.lax.scan(derivative, init=ff_input[0], xs=ff_input)[1]

    # Background current
    I_bg = (G@qy+W@qz).reshape(-1, 1)
    
    # Total feedforward current
    I_feedforward = (F@(lambda_*ff_input+d_input).T+I_bg).T

    readout_step = lambda readout, leak, b, D_scaled, dt, s : readout + dt*(-leak*readout-b+D_scaled@s)

    state = (init_LIF_neurons, r_init, jnp.copy(F), jnp.copy(G), jnp.copy(T[:,0]), jnp.copy(connectivity_scaled), jnp.copy(D_scaled), time_idx)

    def SNN_euler_step_scan(state, I_ff_t):
        delay, x, y_target, lr_F, lr_G, lr_T, threshold_drift, W, connectivity_strength  = params[1:]

        # Apply LIF dynamics
        LIF_neurons, readout, F, G, T, connectivity_scaled, D_scaled, time_idx = state 
        LIF_params = (params[0], T)
        
        next_LIF_neurons = SNN_euler_step(
            LIF_neurons,
            I_ff_t,
            dt,
            LIF_params,
            connectivity_scaled,
            delay=delay
        )

        # Calculate new readout value
        next_r = readout_step(readout, lambda_, b, D_scaled, dt, next_LIF_neurons[:,1])

        # Update weights
        learn = time_idx>learning_buffer
        learn_params =(next_r, next_LIF_neurons, F, G, W, T, x, y_target,connectivity_strength, lr_F, lr_G, lr_T, threshold_drift)       

        def learn_pass(learn_params):
            next_r, next_LIF_neurons,F, G, W, T, x, y_target,connectivity_strength, lr_F, lr_G, lr_T, threshold_drift = learn_params
            D = connectivity_strength*(jnp.append(G,W, axis=1)).T
           
            connectivity = (-(jnp.append(G,W, axis=1))@D)
            return F, G, T, connectivity, D
                                                                                                       

        F_updated, G_updated, T_updated, connectivity_updated, D_updated = jax.lax.cond(learn, update_params, learn_pass, learn_params)
        D_scaled_updated=D_updated*(1/dt)
        connectivity_scaled_updated=connectivity_updated*(1/dt)
    
        
        # Update state
        time_idx += 1
        next_state=(next_LIF_neurons, next_r, F_updated, G_updated, T_updated, connectivity_scaled_updated, D_scaled_updated,time_idx)
    
        return next_state, next_state[:-1]

    final_state, all_states = jax.lax.scan(SNN_euler_step_scan, init=state, xs=I_feedforward)

    LIF_activity, readouts, F_new, G_new, T_new, connectivity_scaled_new, D_scaled_new = all_states
    
    V_m = LIF_activity[:,:,0]
    s = LIF_activity[:,:,1]

    # Compute the solution of the input at the final timestep (where the 4th boundary is lowered)
    solution, _ = solve_QP(np.array(ff_input[-1]).astype('double'), 
                                     np.array(F).astype('double'), 
                                     np.array(G).astype('double'), 
                                     np.array(W).astype('double'), 
                                     np.array(T[:,0]).astype('double'),
                                     np.array(qy).astype('double'), 
                                     np.array(qz).astype('double'),
                                     lambda_)
    
    return V_m, s, t_range, connectivity, D[-1], solution, readouts, F_new[-1], G_new[-1], T_new[-1].reshape([-1,1]), connectivity_scaled_new[-1], D_scaled_new[-1]

def update_params(learn_params):    
    r, LIF_neurons_state, F, G, W, T, x, y_target, connectivity_strength, lr_F, lr_G, lr_T, threshold_drift = learn_params
    M = G.shape[1]
    y = r[:M]
    e = y-y_target
    spikes = LIF_neurons_state[:,1]

    # Update thresholds, feedforward matrix and recurrent connectivity (except W)
    T_update = lambda G, e, s : s*G@e - (1-s)*threshold_drift
    F_update = lambda G, e, x, s : s*(-(G@e)*x)    
    G_update = lambda G, e, y_target, s : s*((G@e)*y_target)

    T_gradient = jax.vmap(T_update, in_axes=(0,None,0))(G, e, spikes)
    F_gradient = jax.vmap(G_update, in_axes=(0,None,None,0))(G, e, x, spikes)
    G_gradient = jax.vmap(G_update, in_axes=(0,None,None,0))(G, e, y_target,spikes)

    # Update parameters
    T += lr_T*T_gradient
    F += lr_F*F_gradient
    G += lr_G*G_gradient

    D = connectivity_strength*(jnp.append(G,W, axis=1)).T
    
    connectivity = (-(jnp.append(G,W, axis=1))@D)

    return F, G, T, connectivity, D
