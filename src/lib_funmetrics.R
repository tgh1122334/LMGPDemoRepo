cdf_approx = function(new_x,x,y)
{
    fun_cdf = approxfun(x, y, ties = "ordered")
    vec_prob = fun_cdf(new_x)
    vec_prob[new_x < min(x)] = 0
    vec_prob[new_x > max(x)] = 1
    return(vec_prob)
}

cdf_approxfun = function(x,y)
{
    f = function(new_x)
    {
        fun_cdf = approxfun(x, y, ties = "ordered")
        vec_prob = fun_cdf(new_x)
        vec_prob[new_x <= min(x)] = 0
        vec_prob[new_x >= max(x)] = 1
        return(vec_prob)
    }
    return(f)
}

pdf_approx = function(new_x, x, y)
{
    fun_cdf = cdf_approxfun(x,y)
    grad(fun_cdf,new_x)
}
pdf_approxfun = function(x,y)
{
    fun_cdf = cdf_approxfun(x,y)
    fun_pdf = function(x)
    {
        val = grad(fun_cdf,x)
        return(val)
    }
    return(f)
}

## calculate the numerical KS distance sup |F_1(x) - F_2(x)|
KS_dist = function(x1, y1, x2, y2)
{
    vec_range = seq(min(x1,x2), max(x1,x2), length.out = 1000)
    vec_p1 = cdf_approx(vec_range, x1, y1)
    vec_p2 = cdf_approx(vec_range, x2, y2)
    # browser()
    # print(vec_range[which.max(abs(vec_p1 - vec_p2)) ])
    return(max(abs(vec_p1 - vec_p2), na.rm = T))
}

KS_dist_L1 = function(x1, y1, x2, y2)
{
    require(MASS)
    vec_range = seq(min(x1,x2), max(x1,x2), length.out = 1000)
    fun_p1 = cdf_approxfun(x1, y1)
    fun_p2 = cdf_approxfun(x2, y2)
    fun_diff = function(new_x)
    {
        return(abs(fun_p1(new_x) - fun_p2(new_x)))
    }
    val = integrate(fun_diff,
        lower = min(vec_range),
        upper = max(vec_range),
        subdivisions=,
        stop.on.error = F
        )$value
    return(val)
}

# KS_dist_row(vec_x, vec_y_true,vec_y_gp)
KS_dist_row = function(x, y_true, y_pre)
{
    num_ksdist = KS_dist(y_true, x, y_pre, x)
    num_ksdistl1 = KS_dist_L1(y_true, x, y_pre, x)
    fun_cdf_true = cdf_approxfun(y_true,x)
    num_fl1 = integrate(fun_cdf_true,lower = 0, upper = max(y_true))$value
    num_ratio = num_ksdistl1 / num_fl1
    return(c(num_ksdist,num_ksdistl1,num_ratio))
}

##  trapezoidal rule
numerical_int = function(fun, lower, upper, subdivisions = 1000)
{
    vec_subint = seq(lower, upper, length.out = subdivisions + 1)
    vec_funval = fun(vec_subint)
    num_delta = (upper - lower)/subdivisions
    val = num_delta * (sum(vec_funval) - vec_funval[1]/2 - vec_funval[subdivisions + 1]/2)
    return(val)
}

### int p(x)log(p(x)/q(x))
.kldiv_fx = function(fun_p, fun_q, vec_prange, vec_qrange)
{
    ### union of range
    vec_range = c(min(vec_prange, vec_qrange), max(vec_prange, vec_qrange))
}

KLdiv = function(p1,p2)
{
    return(0)
}