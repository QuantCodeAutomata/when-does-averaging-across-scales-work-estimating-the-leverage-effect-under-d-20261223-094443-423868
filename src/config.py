"""Experiment parameters. Times are in years, scales and windows in observations."""

# --- Common -----------------------------------------------------------------
TRADING_DAYS_PER_YEAR = 252  # trading days per year, Section 5.1 (T = D/252)
SECONDS_PER_DAY = 23400  # one-second observations in a 6.5 hour session, Section 5.1
SEED = 20261223  # random seed, not specified in the paper
N_JOBS = 4  # worker processes, not specified in the paper

# --- Heston model, Section 5.1 ---------------------------------------------
HESTON_MU = 0.02  # drift of the price, per year
HESTON_KAPPA = 5.0  # mean reversion speed of the variance, per year
HESTON_THETA = 0.04  # long-run variance, per year
HESTON_GAMMA = 0.5  # volatility of variance
HESTON_RHO = -0.7  # correlation of the two Brownian motions
HESTON_X0 = 0.0  # initial log-price
HESTON_V0 = 0.02  # initial spot variance, per year

# --- Noise specifications, Section 5.1 -------------------------------------
NOISE_MA2_POSITIVE = (0.7, 0.5)  # (theta1, theta2) of the first MA(2) noise
NOISE_MA2_NEGATIVE = (-0.7, 0.5)  # (theta1, theta2) of the second MA(2) noise
NOISE_AR1 = 0.7  # AR(1) coefficient
NOISE_SKEW_SHAPE = 1.0  # shape parameter of the skew-normal noise
NOISE_ACF_TRUNCATION = 1e-6  # AR(1) autocorrelations below this are dropped, not specified in the paper

# --- Kernels ----------------------------------------------------------------
TRAPEZOID_EDGE = 1.0 / 16.0  # ramp width of the trapezoidal kernel, Proposition 4.3
NOISY_WINDOW_SHIFT = 2  # window shift s for noisy data, Sections 4.2 and 5.2

# --- Experiment 1: asymptotic normality, Section 5.2 and Table 1 -----------
CLT_PATHS = 5000  # Monte Carlo paths per setting
CLT_DAYS = 1  # horizon in trading days
CLT_NOISE_STD = 1e-3  # noise standard deviation
CLT_NOISE_FREE_WINDOW_CONSTANT = 0.5  # k_H = floor(c * sqrt(n/H)), noise-free
CLT_NOISY_WINDOW_CONSTANT = 1.0  # k_H = floor(c * sqrt(n/H)), noisy
CLT_SALE_SCALE = 15  # SALE scale H
CLT_NOISE_FREE_SCALES = tuple(range(1, 16))  # MSLE scales, noise-free
CLT_NOISE_FREE_WEIGHT_POWER = -1.5  # w_p proportional to H_p**power, noise-free
CLT_SALE_R_INDEPENDENT = 3  # return extension of SALE, independent noise
CLT_SALE_R_DEPENDENT = 6  # return extension of SALE, MA(2) and AR(1) noise
CLT_SCALES_INDEPENDENT = tuple(range(24, 49))  # MSLE scales, independent noise, r_p = floor(H_p/4)
CLT_SCALES_DEPENDENT = tuple(range(24, 49, 3))  # MSLE scales, dependent noise, r_p = 3*floor(2H_p/15)
CLT_AR1_ACF_LAG = 5  # lags of the estimated noise autocovariances for AR(1), Section 5.2
CLT_MA_ACF_LAG = 2  # lags of the estimated noise autocovariances for MA(2), its dependence range
CLT_INDEPENDENT_ACF_LAG = 0  # lags of the estimated noise autocovariances for independent noise

# --- Feasible inference, Section 4.3 ---------------------------------------
REMEDI_GAP = 20  # separation k_n of the ReMeDI autocovariance estimator, not specified in the paper
Q_BLOCK_EXPONENT = 0.8  # noise-free Q estimator: block of floor(n**a) returns, not specified in the paper
Q_WINDOW_EXPONENT = 0.7  # noise-free Q estimator: spot window of floor(n**a) returns, not specified in the paper
Q_NOISY_BLOCK_EXPONENT = 0.9  # noisy Q estimator: block of floor(n**a) returns, not specified in the paper
Q_NOISY_WINDOW_EXPONENT = 0.8  # noisy Q: spot window of floor(n**a) observations, shorter than the block for consistency, not specified in the paper

# --- Experiment 2: finite-sample performance, Sections 4.2 and 5.3 ---------
PERF_PATHS_PAPER = 1000  # Monte Carlo paths per setting, Section 5.3
PERF_PATHS = 1000  # executed Monte Carlo paths per setting
PERF_DAYS = (1, 5, 10, 22)  # horizons in trading days
PERF_NOISE_STDS = (1e-4, 10**-3.5, 1e-3)  # noise standard deviations
PERF_WINDOW_CONSTANT = 1.0  # beta (and tau for noise-free), Section 4.2
PERF_NOISE_FREE_M_CONSTANT = 0.5  # M = floor(c * sqrt(n))
PERF_SPACING_INDEPENDENT = 1  # scale spacing d, independent noise
PERF_SPACING_DEPENDENT = 3  # scale spacing d, MA(2) and AR(1) noise
PERF_WEIGHT_PRUNE = 1e-8  # QP weights below this are treated as zero, not specified in the paper

# --- Scale selection and weights, Section 4.2 ------------------------------
MIN_SCALE_INDEX = 3  # smallest index p considered for the SALE scale p_*
MIN_CENTRAL_FRACTION = 0.5  # required fraction of central returns, "at least n/2"
MIN_UPPER_ENDPOINT = 12  # lower bound of R_S and R_B
UPPER_POWER = 0.75  # R_B = max{12, 2*floor(p_*^(3/4) + 1/2)}
LOWER_FRACTION_DIVISOR = 9  # scales ceil(R/9) <= p <= R and r_p = d*max{1, floor(p/9)}

# --- Experiment 3: empirical study, Section 6 ------------------------------
ETFS = (
    "SPY", "QQQ", "DIA", "IWM", "XLC", "XLY", "XLP", "XLE",
    "XLF", "XLV", "XLI", "XLB", "XLRE", "XLK", "XLU",
)  # Section 6
STOCKS = (
    "AAPL", "AMC", "AMZN", "CLX", "CPB", "GME", "KO", "MRK",
    "MSFT", "NVDA", "PEP", "PFE", "PG", "TAP", "TSLA",
)  # Section 6
SAMPLE_FIRST_YEAR = 2014  # Section 6
SAMPLE_LAST_YEAR = 2023  # Section 6
LATE_START_YEARS = {"XLRE": 2017, "XLC": 2019}  # Section 6
FREQUENCIES = (1, 5)  # sampling intervals in seconds, Section 6
FIVE_DAY_PERIOD = 5  # trading days of the W horizon, Section 6
NOISE_ACF_TRAILING_DAYS = 252  # days used for the noise autocorrelations, Section 6
EMPIRICAL_ACF_LAGS = 2  # number of estimated noise autocorrelations, Section 6
ACF_SIGNIFICANCE_Z = 1.96  # autocorrelations within z standard errors of zero are set to zero, not specified in the paper
CONFIDENCE_Z = 1.96  # pointwise 95% normal interval
OUTLIER_WINDOW = 50  # neighbours on each side of the outlier filter (Barndorff-Nielsen et al. 2009, rule Q4)
OUTLIER_MAD_MULTIPLE = 10.0  # outlier threshold in mean absolute deviations, same rule
JUMP_SAMPLING_SECONDS = 5  # return interval of the jump test, Section 6
JUMP_PREAVERAGING_THETA = 1.0  # pre-averaging window theta*sqrt(n), not specified in the paper
JUMP_THETA_SENSITIVITY = (0.5, 2.0)  # alternative pre-averaging constants reported alongside, not from the paper
JUMP_POWER = 4  # power of the Ait-Sahalia-Jacod-Li (2012) test
JUMP_SCALE_RATIO = 2  # ratio of the two pre-averaging windows
AMZN_EPISODES = ("2018-02", "2020-03")  # months highlighted in Section 6
JUMP_TRUNCATION = 4.0  # truncation level of the local variance in standard deviations, not specified in the paper
JUMP_VARIANCE_BLOCKS = 13  # intraday blocks of the jump-test variance, not specified in the paper
JUMP_BLOCKS_SENSITIVITY = 39  # alternative number of variance blocks, not from the paper
JUMP_TRUNCATION_SENSITIVITY = 8.0  # alternative truncation level, not from the paper
JUMP_RATIO_SENSITIVITY = 3  # alternative ratio of pre-averaging windows, not from the paper
HALF_DAY_SECONDS = 12600  # seconds in an early-close session (9:30-13:00)
EARLY_CLOSE_DAYS = (
    20140703, 20141128, 20141224, 20151127, 20151224, 20161125, 20170703, 20171124,
    20180703, 20181123, 20181224, 20190703, 20191129, 20191224, 20201127, 20201224,
    20211126, 20221125, 20230703, 20231124,
)  # NYSE 13:00 closes in the sample period
EMPIRICAL_KAPPA_STEP = 0.05  # grid of noise autocorrelations in the covariance cache, not specified in the paper
EMPIRICAL_MAX_SCALES_PAPER = None  # no cap: every integer scale of the interval, Section 4.2
EMPIRICAL_MAX_SCALES = 40  # executed cap on the scales of the weight optimization, not specified in the paper
EMPIRICAL_SPACING_INDEPENDENT = 1  # scale spacing d when both autocorrelations are zero, Section 6
EMPIRICAL_SPACING_DEPENDENT = 3  # scale spacing d otherwise, Section 6
EMPIRICAL_CACHE_SIZE = 64  # covariance models kept in memory per process, not specified in the paper
TEST_EMPIRICAL_MONTH = 1  # month of SAMPLE_LAST_YEAR in the market-data test slice, not from the paper

# Finite-sample checks of the empirical interval and jump test on simulated data
CHECK_DIURNAL_SHAPES = (0.0, 6.0)  # U-shape parameter of the intraday variance (0 flat), not from the paper
CHECK_NOISE_STDS = (5e-5, 3e-4)  # i.i.d. noise standard deviations, not from the paper
CHECK_INTERVAL_DAYS = 5  # days per estimate, the W horizon of Section 6
CHECK_INTERVAL_PATHS = 200  # simulated periods per setting, not from the paper
CHECK_JUMP_DAYS = 2000  # simulated jump-free days per setting, not from the paper
SAMPLE_TRADING_DAYS = 2516  # trading days of 2014-2023, Section 6
