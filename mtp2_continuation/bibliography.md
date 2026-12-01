# bibliography.md

Status: details written from memory — **verify volume/pages/DOI before final submission** (tick ✔ when checked).
Key = suggested BibTeX key. "Use" = where it goes in the thesis.

## Pairs trading & statistical arbitrage
| Key | Reference | Use | ✔ |
|---|---|---|---|
| gatev2006 | Gatev, E., Goetzmann, W. N., & Rouwenhorst, K. G. (2006). Pairs trading: Performance of a relative-value arbitrage rule. *Review of Financial Studies*, 19(3), 797–827. | Origin, distance method | |
| vidyamurthy2004 | Vidyamurthy, G. (2004). *Pairs Trading: Quantitative Methods and Analysis*. Wiley. | Cointegration framework | |
| doFaff2010 | Do, B., & Faff, R. (2010). Does simple pairs trading still work? *Financial Analysts Journal*, 66(4), 83–95. | Declining profitability motivates ML | |
| krauss2017review | Krauss, C. (2017). Statistical arbitrage pairs trading strategies: Review and outlook. *Journal of Economic Surveys*, 31(2), 513–545. | Taxonomy of approaches | |
| avellaneda2010 | Avellaneda, M., & Lee, J.-H. (2010). Statistical arbitrage in the US equities market. *Quantitative Finance*, 10(7), 761–782. | PCA factors, OU s-score | |
| elliott2005 | Elliott, R. J., van der Hoek, J., & Malcolm, W. P. (2005). Pairs trading. *Quantitative Finance*, 5(3), 271–276. | OU spread model | |
| leung2015 | Leung, T., & Li, X. (2015). *Optimal Mean Reversion Trading*. World Scientific. | OU optimal entry/exit | |
| chan2013 | Chan, E. P. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley. | Rolling/Kalman hedge ratio | |
| bhagat2023 | Bhagat, P., Marr, M., Srinivasan, P., & Zhang, H. (2023). Pairs trading algorithm development for FLXAI. Senior Design Day, Univ. of Rochester. | BTP2 inspiration | |

## ML / DL for pairs trading & stat-arb (core of Direction A)
| Key | Reference | Use | ✔ |
|---|---|---|---|
| sarmento2020 | Sarmento, S. M., & Horta, N. (2020). Enhancing a pairs trading strategy with the application of machine learning. *Expert Systems with Applications*, 158, 113490. | **Primary reference**: PCA+OPTICS selection, LSTM/encoder-decoder forecasting rule | |
| krauss2017dnn | Krauss, C., Do, X. A., & Huck, N. (2017). Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage on the S&P 500. *European Journal of Operational Research*, 259(2), 689–702. | ML stat-arb on S&P 500 | |
| fischer2018 | Fischer, T., & Krauss, C. (2018). Deep learning with long short-term memory networks for financial market predictions. *European Journal of Operational Research*, 270(2), 654–669. | LSTM in finance | |
| guijarro2021 | Guijarro-Ordonez, J., Pelger, M., & Zanotti, G. (2021). Deep learning statistical arbitrage. arXiv:2106.04028. | CNN+Transformer stat-arb (related work) | |
| kim2019 | Kim, T., & Kim, H. Y. (2019). Optimizing the pairs-trading strategy using deep reinforcement learning with trading and stop-loss boundaries. *Complexity*, 2019, 3582516. | DRL (related work / future) | |
| brim2020 | Brim, A. (2020). Deep reinforcement learning pairs trading with a double deep Q-network. *IEEE CCWC 2020*. | DRL (related work) | |
| lopezdeprado2018 | López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. | Leakage, walk-forward, meta-labelling (future work) | |

## Copulas
| Key | Reference | Use | ✔ |
|---|---|---|---|
| sklar1959 | Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges. *Publ. Inst. Statist. Univ. Paris*, 8, 229–231. | Sklar's theorem | |
| liew2013 | Liew, R. Q., & Wu, Y. (2013). Pairs trading: A copula approach. *Journal of Derivatives & Hedge Funds*, 19(1), 12–30. | Conditional-probability rule | |
| xie2016 | Xie, W., Liew, R. Q., Wu, Y., & Zou, X. (2016). Pairs trading with copulas. *Journal of Trading*, 11(3), 41–52. | Mispricing-index rule | |
| nelsen2006 | Nelsen, R. B. (2006). *An Introduction to Copulas* (2nd ed.). Springer. | Archimedean families, τ inversion | |

## Statistical tests & time-series
| Key | Reference | Use | ✔ |
|---|---|---|---|
| engle1987 | Engle, R. F., & Granger, C. W. J. (1987). Co-integration and error correction. *Econometrica*, 55(2), 251–276. | EG test | |
| kpss1992 | Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. *Journal of Econometrics*, 54(1–3), 159–178. | KPSS guard | |
| hurst1951 | Hurst, H. E. (1951). Long-term storage capacity of reservoirs. *Trans. ASCE*, 116, 770–799. | Hurst exponent | |
| box2015 | Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). *Time Series Analysis: Forecasting and Control* (5th ed.). Wiley. | ARIMA | |
| diebold1995 | Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263. | DM test | |
| hln1997 | Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291. | Small-sample DM correction | |
| campbell2008 | Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample. *Review of Financial Studies*, 21(4), 1509–1531. | R²_OOS | |
| koenker1978 | Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50. | Quantile / pinball loss | |
| lo2002 | Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal*, 58(4), 36–52. | Sharpe standard errors | |
| bailey2014 | Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management*, 40(5), 94–107. | Multiple-testing caveat | |

## Machine learning methods
| Key | Reference | Use | ✔ |
|---|---|---|---|
| ankerst1999 | Ankerst, M., Breunig, M. M., Kriegel, H.-P., & Sander, J. (1999). OPTICS: Ordering points to identify the clustering structure. *ACM SIGMOD*, 49–60. | Clustering | |
| hochreiter1997 | Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. | LSTM | |
| bai2018 | Bai, S., Kolter, J. Z., & Koltun, V. (2018). An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. arXiv:1803.01271. | TCN | |
| vaswani2017 | Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS 30*. | Transformer | |
| nie2023 | Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A time series is worth 64 words: Long-term forecasting with Transformers. *ICLR 2023*. | PatchTST-style TS transformer | |
| ansari2024 | Ansari, A. F., et al. (2024). Chronos: Learning the language of time series. *TMLR*. arXiv:2403.07815. | Foundation models (future work) | |
| friedman2001 | Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232. | Gradient boosting | |
| kingma2015 | Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR 2015*. | Optimiser | |

## Software
| Key | Reference | ✔ |
|---|---|---|
| pytorch2019 | Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS 32*. | |
| sklearn2011 | Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830. | |
| statsmodels2010 | Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. *Proc. 9th Python in Science Conf.* | |
