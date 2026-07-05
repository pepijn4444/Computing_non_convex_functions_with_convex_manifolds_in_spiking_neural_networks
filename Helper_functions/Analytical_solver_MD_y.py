import numpy as np

def G_init(M, epsilon=1e-9, g=1.0):
    """
    Initializes G based on float g. 
    Inputs:
        M (int) Number of readout dimensions of y
        epsilon (float) Error term. This is added to G to prevent numerical issues that arise for 0-values.
        g (float) Coefficient used for initializing G. The lower g, the 'flatter' the boundary surface.
    Returns:
        G (array) Used for recurrent connectivity
    """
    return (g*np.append(-np.eye(M)+epsilon, np.ones([1,M])/np.sqrt(M), axis=0))


def fit_line_MD_y(a, b, g, F_0=0., T_0=0.):
    """
    Fits a line y=ax+b, where y is allowed to be multidimensional.
    Inputs:
        a (array) Vector of slopes 
        b (array) Vector of intercepts
        g (float) Coefficient used for initializing G
        F_0 (float) F-value of first neuron
        T_0 (float) Threshold of first neuron
    Returns:
        F (array) Feedforward matrix
        G (array) Used for recurrent connectivity
        W (array) Used for recurrent connectivity. Is always set to 1.
        T (array) Thresholds of all neurons
    """
    # Number of y-dimensions
    M = len(a)

    # Initialize G
    G = G_init(M, g=g)

    # Derive F values based on F_0
    F = np.zeros((M+1, 1))
    F[0] = F_0
    for bound in range(1,M):
        F[bound]=g*(a[bound-1]-a[bound])+F[bound-1]
    F[M]=((np.sqrt(M)+M)*(F[M-1]+g*a[M-1])-np.sum(F[:M]))/np.sqrt(M)

    # Derive T values based on T_0
    T = np.zeros(M+1)
    T[0] = T_0
    for bound in range(1,M):
        T[bound]=g*(b[bound]-b[bound-1])+T[bound-1]
    T[M]=((np.sqrt(M)+M)*(T[M-1]-g*b[M-1])-np.sum(T[:M]))/np.sqrt(M)

    # W is set to 1 for all neurons
    W = np.ones([M+1,1])
    
    return F, G, W, T

def solve_F_new(active_new, new_slopes, F, g):
    """
    Derive the F values of M new boundaries such that the readout is steered towards the new slopes.
    Inputs:
        active_new (array) Indices of the boundaries that will be active after the bending point.
        new_slopes (array) New slopes after the bending point
        F (array) Feedforward matrix before adding the new boundaries
        g (float) Coefficient used for initializing G.
    Returns:
        F_new (array) The F-values of the new boundaries
    """
    # Old bound that remains active
    old_bound = np.argmin(active_new)

    M = len(active_new)-1
    
    # Solve F as a system of linear equations. We explicitly solve 
    A = -1*np.eye(M)
    A+= 1/(np.sqrt(M)+M)
    A = np.append(A, np.full((M,1), np.sqrt(M)/(np.sqrt(M)+M)), axis=1)

    sol = g*new_slopes-A[:,old_bound]*F[np.min(active_new)]
    
    mask = np.ones(M+1, dtype=bool)
    mask[old_bound]=False
    
    return np.linalg.solve(A[:,mask], sol)


def solve_T_new(active_new, active_old, x_break, F, T):
    """
    Derive the T values of M new boundaries such that the boundaries become active at x_break.
    Inputs:
        active_new (array) Indices of the boundaries that will be active after the bending point.
        active_old (array) Indices of the boundaries that were active before the bending point.
        x_break (float) The x-value at which the function should bend.
        F (array) Feedforward matrix, including the new boundaries.
    Returns:
        T_new (array) The T-values of the new boundaries
    """
    M = len(active_new)-1
    T_new = np.zeros(M)
    add_idx = 0
    
    # Only add thresholds of the new bounds to T_new
    for (i, bound) in enumerate(active_old):
        if bound==active_new[i]:
            pass
        else:
            T_new[add_idx]=(F[active_new[i]]-F[bound])*x_break+T[active_old[i]]
            add_idx += 1
    return T_new

def add_bounds(F, G, W, T, new_slopes, active_bounds, x_break, g):
    """
    Add M boundaries to a network such that the y-readout follows M new slopes for x>=x_break.
    Inputs:
        F (array) Feedforward matrix before adding new boundaries
        G (array) Used for recurrent connectivity. 
        W (array) Used for recurrent connectivity.
        T (array) Thresholds of old boundaries.
        new_slopes (array) New slopes after the bending point
        active_bounds (Array) Indices of boundaries that at x_break
        g (float) Coefficient used for initializing G
    Returns:
        F_ (array) Updated F
        G_ (array) Updated G
        T_ (array) Updated thresholds
        W_ (array) Updated W
        new_active_bounds (array) Indices of boundaries that are active for x>=x_break.
    """
    M = len(active_bounds)-1
    
    # New boundary indices to add
    bounds_add = np.arange(np.max(active_bounds)+1, np.max(active_bounds)+1+M, 1)
    
    # For each boundary (this boundary will remain active)
    for i in range(len(active_bounds)):
        # Create new active bounds indices by replacing all active bounds, except boundary i
        to_add_idx = 0
        new_active_bounds = np.copy(active_bounds)
        for j in range(len(new_active_bounds)):
            if j != i:
                new_active_bounds[j]=bounds_add[to_add_idx]
                to_add_idx += 1

        # Solve for F
        F_new = solve_F_new(new_active_bounds, new_slopes, F, g)
                
        # Check if valid solution. 
        # A solution is valid iff the F-values of all new active bounds are higher than the ones they overtake.
        F_old_check = list(F[active_bounds])
        F_old_check.pop(i)
        diff_F = F_new-np.array(F_old_check).flatten()
        valid = np.all(diff_F>0)

        if valid:
            # Add new F-values
            F_ = np.append(F, F_new.reshape(-1,1), axis=0)

            # Add new T-values
            T_new = solve_T_new(new_active_bounds, active_bounds, x_break, F_, T)
            T_ = np.append(T, T_new)

            # Add new W-values
            W_ = np.append(W, np.ones([M,1]), axis=0)

            # Add new G-values
            G_add = list(G[active_bounds])
            G_add.pop(i)
            G_ = np.append(G, np.array(G_add), axis=0)
                
            
            return F_, G_, T_, W_,new_active_bounds
    # If no solution is valid, return None. Should be impossible.
    return None


def PWL_approximation_MD(f, x_breaks):
    M = len(f(0.))
    slopes = np.zeros([M, len(x_breaks)+1])
    dx = (np.max(x_breaks)-np.min(x_breaks))/len(x_breaks)
    
    for (i,x) in enumerate(x_breaks[:-1]):
        slopes[:,i+1]=(f(x_breaks[i+1])-f(x))/dx

    b = f(x_breaks[0])-slopes[:,0]*x_breaks[0]

    return slopes, b
    