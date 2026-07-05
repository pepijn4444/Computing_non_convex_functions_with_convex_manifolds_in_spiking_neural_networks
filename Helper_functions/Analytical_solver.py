import numpy as np

def fit_line_1D(slope, intercept, g, F_A=0, T_A=0):
    """
    Returns boundary parameters that fit the 1D function with given slope (a) and intercept (b) in the y dimension.
    Inputs:
        slope (float) Slope of target line
        intercept (float) Intercept of target line
        g (float) one of the binary G-values
        F_A (float) Optional value for initializing F of boundary A
        T_A (float) Optional value for initializing T of boundary A
    Return:
        F (array) slope of boundary in x-dimension 
        G (array) slope of boundary in y-dimension
        W (array) currently fixed to 1
        T (array) controls height of boundaries
    """
    W = np.ones([2,1])
    G_A = g
    G_B = -g

    F_B = F_A-2*slope*g
    T_B = 2*intercept*g+T_A

    F = np.array([F_A, F_B]).T
    G = np.array([G_A, G_B]).T
    T = np.array([T_A, T_B]).T

    return F, G, W, T

def piecewise_linear_function_1D(b, slopes, x_breaks, x_range):
    """
    Computes y-values of a piecewise linear function for a given x range.
    Inputs:
        b (float) Intercept (the function starts as a_1*x+b)
        slopes (array) List of slope values
        x_breaks (array) List of x-points to change the slope value. Length should always be one less than the length of the slope list.
        x_range (array) Range of x-values to compute over. It is assumed the range makes uniform steps.
    Return:
        ys (array) Computed y-values.
    """
    # Step size
    dx = (x_range[-1]-x_range[0])/len(x_range)

    # Initialize the first y as following the 1st slope and intercept
    ys = np.zeros(len(x_range))
    ys[0] = x_range[0]*slopes[0]+b

    current_slope = slopes[0]
    segment_nr = 0
    for (i,x) in enumerate(x_range[:-1]):
        # If x is higher than the next x_break in line and the line is not following the last slope
        if segment_nr < len(slopes)-1 and x>=x_breaks[segment_nr]:
            # Change slope
            segment_nr += 1
            current_slope = slopes[segment_nr]
        
        ys[i+1]=ys[i]+dx*current_slope
    return ys

def add_boundary_1D(x_break, slope_old, slope_new, F, G, W, T, active_bound_1, active_bound_2, g):
    """
    Adds a new boundary to insert a new 'breaking point' in a 1D piecewise linear function.
    Inputs:
        x_break (float) New x-location to add a breaking point. Assumes x_break is higher than previous breaking points
        slope_old (float) The slope at x_break prior to breaking
        slope_new (float) The slope such that slope = slope_new for x>= x_break
        F (array) F params of previous boundaries
        G (array) G params of previous boundaries
        W (array) W params of previous boundaries
        T (array) T params of previous boundaries
        active_bound_1 (int) The currently active bound at x>=x_break with G=g
        active_bound_2 (int) The currently active bound at x>=x_break with G=-g
        g (float) one of the binary G-values
    Return:
        F_ (array) Updated F params
        G_ (array) Updated G params
        W_ (array) Updated W params
        T_ (array) Updated T params
        active_bound_1 (int) Updated active bound 1. Either the previous active_bound_1, or the new boundary
        active_bound_2 (int) Updated active bound 1. Either the previous active_bound_1, or the new boundary
        
    """
    W_new = 1
    if slope_new >= slope_old:
        G_new = g
        F_new = 2*slope_new*g+F[active_bound_2]
        T_new = x_break*(F_new-F[active_bound_1])+T[active_bound_1]
        active_bound_1 = len(F)
    else:
        G_new = -g
        F_new = F[active_bound_1]-2*slope_new*g
        T_new = x_break*(F_new-F[active_bound_2])+T[active_bound_2]
        active_bound_2 = len(F)

    F_ = np.append(F, F_new).reshape([-1, 1])
    G_ = np.append(G, G_new).reshape([-1, 1])
    W_ = np.append(W, W_new).reshape([-1, 1])
    T_ = np.append(T, T_new).reshape([-1, 1])

    return F_, G_, W_, T_, active_bound_1, active_bound_2

def PWL_approximation_1D(f, x_breaks):
    """
    Finds slopes and an intercept that give a 1D piecewise-linear approximation of a given function f.
    Inputs:
        f (function) The 1D function x->y 
        x_breaks (int) List of breaks. The larger, the better the approximation.
    Return:
        slopes (array) List of slope coefficients at the breaking points
        b (float) Intercept value
    """
    slopes = np.zeros(len(x_breaks)+1)
    dx = (np.max(x_breaks)-np.min(x_breaks))/len(x_breaks)
    
    for (i,x) in enumerate(x_breaks[:-1]):
        slopes[i+1]=(f(x_breaks[i+1])-f(x))/dx

    b = f(x_breaks[0])-slopes[0]*x_breaks[0]

    return slopes, b

def universal_PWLF_approximator_1D(x_breaks, slopes, b, T_A=0, F_A=0, g=1):
    # Initalize first two bounds
    F, G, W, T = fit_line_1D(slopes[0], b, T_A=T_A, F_A=F_A, g=g)
    active_bound_1= 0
    active_bound_2 =1
    
    for (i,x_break) in enumerate(x_breaks):
        slope_old=slopes[i]
        slope_new=slopes[i+1]
        F, G, W, T, active_bound_1, active_bound_2  = add_boundary_1D(x_break, slope_old, slope_new, F, G, W, T, active_bound_1, active_bound_2, g)
    return F, G, W, T