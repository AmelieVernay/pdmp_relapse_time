#! /usr/bin/Rscript
suppressPackageStartupMessages(library(dplyr))
library(survival)

fitted_times <- read.csv('fitted_survival_times.csv', sep=',')

surv_est <- function(formula, data) {
    fit <- survfit(formula, data)                      # survival analysis (KM est.)
    fit.wbl <- survreg(formula, data, dist='weibull')  # survival regression
    
    n = summary(fit)$table[3]
    events = summary(fit)$table[4]
    
    return(
        list(
            fit=fit,
            censor_rate = (n - events) / n,
            fit.wbl=fit.wbl,
            lam.w=exp(-coef(fit.wbl)),
            gam=1/fit.wbl$scale
        )
    )
}

estimate_weibull_param <- function(data) {
    x <- surv_est(Surv(survival_time_hat, event_hat) ~ 1, data = data)
    return(list(w_shape = x$gam, w_scale = 1/x$lam.w, censor_rate = x$censor_rate))
}


variable <- fitted_times$variable_parameter[1]

results <- fitted_times %>%
    group_by(across(all_of(variable))) %>%
    do(data.frame(val = estimate_weibull_param(.))) %>%
    rename('weibull_shape_hat' = 'val.w_shape', 'weibull_scale_hat' = 'val.w_scale', 'censor_rate_hat' = 'val.censor_rate')


write.csv(results, 'survival_analysis.csv', row.names=FALSE)

### Only to plot the survival curve on the real dataset
#library(ggfortify)

#fwbl <- function(t) { pweibull(t, shape=x$gam, scale=1/x$lam.w, low=FALSE) }
#fgamma <- function(t) { pgamma(t, shape=4, scale=250, low=FALSE) } 

#plot_surv <- function(x, ...) {
#    xmax <- seq(0, max(x$fit$time), len=1000)
#    autoplot(x$fit, surv.colour = '#E69F00', censor.colour = '#BC6C25') +
#       geom_function(fun = fwbl, colour = 'black', linetype='dashed') +
#       #geom_function(fun = fgamma, colour = 'black', linetype = 'dashed') +
#       xlab('time') + ylab('survival') +
#       theme_bw() +
#       theme(
#           legend.title = element_blank(),
#           legend.position = 'none',
#           text=element_text(size=16),
#       )
#}

#x <- surv_est(Surv(survival_time_hat, event_hat) ~ 1, data = fitted_times)
#p <- plot_surv(x)
#ggsave('survival_curve_s1.pdf', p)
