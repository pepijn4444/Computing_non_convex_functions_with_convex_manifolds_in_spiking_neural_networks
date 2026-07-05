import numpy as np
import quadprog
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

def solve_QP(x, F, G, W, T, qy, qz, lambda_):
    # Put everything in QP format
    GW = np.append(G,W, axis=1)
    D = GW.T
    G_ = np.identity(D.shape[0])*lambda_
    a = np.append(-qy, -qz)
    b = (F@x - T)
    C = D

    sol, f, xu, it, lang, iact = quadprog.solve_qp(G_, a, C, b)
    
    return sol, iact

def draw_2D_boundary(neuron, F, G, W, T, x, y_range, color='k'):
    """
    Plots the y2 boundary values for a neuron in a given range of y1 values.
    Inputs:
        neuron (int) Neuron number
        F (array) Feedforward connectivity matrix
        G (array) Used for recurrent connectivity. Gives the orientation of the boundaries in y space
        W (array) Used for recurrent connectivity. Gives the orientation of the boundaries in z space
        T (array) Gives threshold values of the neurons
        x (array) Input value
        y_range (array) Range of y1 values for which to compute the boundary
        color (str) Color for boundary plotting
    Returns:
        None
    """
    solve_2D_boundary = lambda G_vect, W_vect, F_vect, x, T_scalar, y : ((jnp.dot(F_vect, x)-T_scalar)-jnp.dot(G_vect[0], y))/W_vect[0]
    
    G_vect = G[neuron]
    W_vect = W[neuron]
    F_vect = F[neuron]
    T_scalar = T[neuron]
    
    boundary = solve_2D_boundary(G_vect, W_vect, F_vect, x, T_scalar, y_range)

    plt.fill_between(y_range, boundary-400, boundary, alpha=0.1, color=color)
    plt.plot(y_range, boundary, color=color)
    plt.xlabel('y')
    plt.ylabel('z')
    plt.title('2D-readout with linear bounds')

def solve_MD_boundary_element(F_vect, G_vect, W_vect, x, T_scalar, readout): 
    """
    Inputs:
        F_vect (array) A vector of the feedforward connectivity corresponding to a single neuron
        G_vect (array) A vector of the boundary orientation in the y space of a single neuron
        W_vect (array) A vector of the boundary orientation in the z space of a single neuron
        x (array) Input of SNN
        T_scalar (float) The scalar value of the threshold of the neuron
        readout (Array) A vector with readout values. N-1 out of N readout values of the vectors are float values, and the Nth is unknown (specified as jnp.nan).
    """
    GW_vect = jnp.append(G_vect,W_vect)
    unknown_dimension = jnp.sum(jnp.array([jnp.isnan(readout[i])*i for i in range(len(readout))])) #derive unknown dimension
    return (jnp.dot(F_vect, x)-T_scalar-jnp.nansum(GW_vect*readout))/GW_vect[unknown_dimension]

def solve_MD_boundary(neuron, F, G, W, T, x, readout_ranges):  
    """
    Solves a threshold boundary in a multidimensional space.
    The given boundary is a hyperplane, and gives the values for the unspecified dimension as a function of the other dimensions.
    This function assumes that N-1 out of N ranges in readout_ranges consist of float values, and the Nth is unknown (specified as jnp.array([jnp.nan])). 
    Inputs:
        neuron (int) Neuron number
        F (array) Feedforward connectivity matrix
        G (array) Used for recurrent connectivity. Gives the orientation of the boundaries in y space
        W (array) Used for recurrent connectivity. Gives the orientation of the boundaries in z space
        T (array) Gives threshold values of the neurons
        x (array) Incoming input. Shape should be [n_input_points, K]
        readout_ranges (array) Ranges of all dimensions using a meshgrid. Shape: (nr of dimensions, range of dim 1, range of dim 2, range of dim 3...)
    Return:
        boundary (array) The boundary value of the unknown dimension. Shape: (range of dim 1, range of dim 2, range of dim 3, ...). 
    """
    # Index connectivity parameters based on neuron nr
    G_vect = G[neuron]
    W_vect = W[neuron]
    F_vect = F[neuron]
    T_scalar = T[neuron]

    # Apply a vmap to the input
    bound_vmap = jax.vmap(solve_MD_boundary_element, in_axes=(None, None, None, 0, None, None))

    # Apply a vmap to the first readout dimension 
    bound_vmap = jax.vmap(bound_vmap, in_axes=(None, None, None, None, None, 1))

    # Consecutively apply a vmap to all other readout dimensions
    for dim in range(1, len(readout_ranges)):
        bound_vmap = jax.vmap(bound_vmap, in_axes=(None, None, None, None, None, dim+1))

    # Calculate boundary values
    boundary = bound_vmap(F_vect, G_vect, W_vect, x, T_scalar, readout_ranges)

    return boundary   