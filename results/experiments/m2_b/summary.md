# Experiment `m2_b`

One shared normalization per workflow across all policies below. IGD ↓ · HV_jin ↑ · Imprecision ↓ · PIBI ↓ · HV_hi ↑. Agent policies: each eval seed is averaged over training seeds. Symbols: Wilcoxon signed-rank test (paired by seed, 5%) against *nsga2_mid_nb* — `+` better, `−` worse, `=` no significant difference.

## Overall (mean over workflows; rank by IGD)

| Policy | mean rank | IGD | HV_jin | Imprecision | PIBI | HV_hi | +/−/= vs nsga2_mid_nb (IGD, HV_jin, Imprecision) |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 1.00 | 0.009686 | 0.8679 | 83.02 | 1.795 | 0.5869 | (reference) |

## cybershake_100@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.00438 ± 0.0002 | 0.8668 ± 0.00064 | 63 ± 0.54 | 1.837 ± 0.0005 | 0.6644 ± 0.00047 | 105 | 1.00 |

## cybershake_100@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.007095 ± 0.00059 | 0.9123 ± 0.00067 | 61.75 ± 0.81 | 1.719 ± 0.0033 | 0.7255 ± 0.001 | 105 | 1.00 |

## cybershake_100@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01344 ± 0.0032 | 1.019 ± 0.0017 | 58.45 ± 1.1 | 1.383 ± 0.019 | 0.8659 ± 0.0025 | 105 | 1.00 |

## cybershake_400@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.004789 ± 0.00036 | 0.7977 ± 0.0012 | 82.53 ± 1.1 | 2.019 ± 0.0029 | 0.4947 ± 0.001 | 105 | 1.00 |

## cybershake_400@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.007234 ± 0.00065 | 0.8212 ± 0.0019 | 78.29 ± 0.81 | 1.94 ± 0.002 | 0.5442 ± 0.00091 | 105 | 1.00 |

## cybershake_400@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01903 ± 0.0036 | 0.8882 ± 0.0048 | 73.86 ± 1.4 | 1.705 ± 0.011 | 0.6454 ± 0.003 | 105 | 1.00 |

## cybershake_1000@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01203 ± 0.0044 | 0.8031 ± 0.0037 | 97.39 ± 2.4 | 1.995 ± 0.0073 | 0.4371 ± 0.0055 | 105 | 1.00 |

## cybershake_1000@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01197 ± 0.0044 | 0.817 ± 0.0045 | 94.96 ± 1.9 | 1.946 ± 0.0077 | 0.4634 ± 0.0056 | 105 | 1.00 |

## cybershake_1000@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.02557 ± 0.0095 | 0.8649 ± 0.0071 | 87.74 ± 2.1 | 1.736 ± 0.019 | 0.5529 ± 0.0089 | 105 | 1.00 |

## epigenomics_100@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.004461 ± 0.00023 | 0.8658 ± 0.0011 | 62.44 ± 1 | 1.839 ± 0.0016 | 0.6647 ± 0.0012 | 105 | 1.00 |

## epigenomics_100@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.007102 ± 0.00024 | 0.9365 ± 0.0012 | 61.89 ± 0.55 | 1.635 ± 0.0031 | 0.7592 ± 0.00099 | 105 | 1.00 |

## epigenomics_100@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01558 ± 0.0015 | 0.9878 ± 0.0034 | 70.38 ± 1.3 | 1.373 ± 0.022 | 0.7961 ± 0.0043 | 105 | 1.00 |

## epigenomics_400@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.005816 ± 0.0012 | 0.8045 ± 0.0028 | 83.56 ± 1.8 | 1.998 ± 0.0031 | 0.5007 ± 0.00071 | 105 | 1.00 |

## epigenomics_400@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.008307 ± 0.0019 | 0.853 ± 0.0027 | 79.23 ± 1.6 | 1.85 ± 0.0024 | 0.5781 ± 0.0014 | 105 | 1.00 |

## epigenomics_400@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01726 ± 0.0026 | 0.9153 ± 0.0039 | 81.51 ± 1.5 | 1.606 ± 0.012 | 0.659 ± 0.0049 | 105 | 1.00 |

## epigenomics_1000@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.009274 ± 0.0042 | 0.7896 ± 0.0055 | 103.3 ± 2.5 | 2.05 ± 0.0064 | 0.3955 ± 0.0047 | 105 | 1.00 |

## epigenomics_1000@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01085 ± 0.0027 | 0.7942 ± 0.0045 | 102.6 ± 2.9 | 2.002 ± 0.0063 | 0.4149 ± 0.0038 | 105 | 1.00 |

## epigenomics_1000@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01687 ± 0.003 | 0.8451 ± 0.0071 | 101.2 ± 1.3 | 1.782 ± 0.02 | 0.4941 ± 0.0092 | 105 | 1.00 |

## inspiral_100@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.004306 ± 0.00021 | 0.8817 ± 0.00081 | 63.35 ± 1.1 | 1.801 ± 0.00079 | 0.6825 ± 0.00066 | 105 | 1.00 |

## inspiral_100@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.006 ± 0.0003 | 1.004 ± 0.00089 | 59.49 ± 1.1 | 1.443 ± 0.0028 | 0.8502 ± 0.0015 | 105 | 1.00 |

## inspiral_100@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01345 ± 0.00079 | 1.006 ± 0.0011 | 69.97 ± 1.3 | 1.342 ± 0.0058 | 0.8138 ± 0.002 | 105 | 1.00 |

## inspiral_400@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.005155 ± 0.00056 | 0.8047 ± 0.0026 | 80.43 ± 1.2 | 1.986 ± 0.0026 | 0.5161 ± 0.00095 | 105 | 1.00 |

## inspiral_400@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.006731 ± 0.0015 | 0.8462 ± 0.0028 | 81.28 ± 1.4 | 1.873 ± 0.003 | 0.5661 ± 0.00089 | 105 | 1.00 |

## inspiral_400@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01224 ± 0.0035 | 0.9319 ± 0.0036 | 84.69 ± 1.9 | 1.557 ± 0.0065 | 0.6682 ± 0.0026 | 105 | 1.00 |

## inspiral_1000@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.006045 ± 0.0014 | 0.8051 ± 0.0052 | 100.3 ± 1.8 | 2.002 ± 0.007 | 0.4283 ± 0.0044 | 105 | 1.00 |

## inspiral_1000@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01093 ± 0.0037 | 0.8122 ± 0.0046 | 101.2 ± 2.2 | 1.951 ± 0.011 | 0.4414 ± 0.0063 | 105 | 1.00 |

## inspiral_1000@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01232 ± 0.0028 | 0.7999 ± 0.0067 | 116.8 ± 1.3 | 1.938 ± 0.016 | 0.3981 ± 0.0084 | 105 | 1.00 |

## montage_100@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.004215 ± 0.00019 | 0.8764 ± 0.0008 | 63.54 ± 0.52 | 1.815 ± 0.0014 | 0.6755 ± 0.00084 | 105 | 1.00 |

## montage_100@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.005934 ± 0.00033 | 0.9276 ± 0.001 | 62.71 ± 0.71 | 1.675 ± 0.0026 | 0.7443 ± 0.0012 | 105 | 1.00 |

## montage_100@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01374 ± 0.0013 | 1.003 ± 0.0013 | 64.04 ± 1.2 | 1.399 ± 0.011 | 0.8293 ± 0.0022 | 105 | 1.00 |

## montage_400@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.004418 ± 0.00051 | 0.7995 ± 0.0015 | 85.92 ± 0.72 | 2.026 ± 0.0022 | 0.4862 ± 0.00059 | 105 | 1.00 |

## montage_400@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.006844 ± 0.0019 | 0.8416 ± 0.0027 | 81.26 ± 1.8 | 1.891 ± 0.0027 | 0.5565 ± 0.0004 | 105 | 1.00 |

## montage_400@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01156 ± 0.0018 | 0.891 ± 0.0029 | 79.44 ± 1.8 | 1.697 ± 0.0044 | 0.6312 ± 0.0023 | 105 | 1.00 |

## montage_1000@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.006439 ± 0.0016 | 0.7917 ± 0.0066 | 104.7 ± 2.6 | 2.054 ± 0.0044 | 0.3915 ± 0.0061 | 105 | 1.00 |

## montage_1000@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01506 ± 0.0082 | 0.8014 ± 0.0035 | 101.8 ± 3 | 1.991 ± 0.0096 | 0.4198 ± 0.0055 | 105 | 1.00 |

## montage_1000@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01404 ± 0.0034 | 0.8312 ± 0.0038 | 101.8 ± 1.6 | 1.831 ± 0.0093 | 0.471 ± 0.0043 | 105 | 1.00 |

## sipht_100@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.004208 ± 0.00018 | 0.8976 ± 0.00084 | 66.71 ± 0.98 | 1.756 ± 0.00071 | 0.6908 ± 0.0007 | 105 | 1.00 |

## sipht_100@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.00562 ± 0.00028 | 0.9696 ± 0.00071 | 65.5 ± 1.1 | 1.549 ± 0.0023 | 0.7875 ± 0.00079 | 105 | 1.00 |

## sipht_100@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01434 ± 0.0013 | 1.049 ± 0.0013 | 72.58 ± 1.1 | 1.191 ± 0.0043 | 0.8638 ± 0.0017 | 105 | 1.00 |

## sipht_400@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.005348 ± 0.0013 | 0.8031 ± 0.0024 | 82.49 ± 0.88 | 2.01 ± 0.0024 | 0.5054 ± 0.00048 | 105 | 1.00 |

## sipht_400@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.006837 ± 0.0016 | 0.8441 ± 0.0035 | 78.17 ± 1.5 | 1.871 ± 0.0045 | 0.5725 ± 0.0016 | 105 | 1.00 |

## sipht_400@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.01096 ± 0.002 | 0.9059 ± 0.0032 | 91.41 ± 1.5 | 1.622 ± 0.0052 | 0.6183 ± 0.0021 | 105 | 1.00 |

## sipht_1000@x1

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.00698 ± 0.0031 | 0.7929 ± 0.0045 | 100.9 ± 1.4 | 2.044 ± 0.0046 | 0.4086 ± 0.0031 | 105 | 1.00 |

## sipht_1000@x20

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.007221 ± 0.0027 | 0.7803 ± 0.0041 | 106.7 ± 1.9 | 2.047 ± 0.0041 | 0.3858 ± 0.0025 | 105 | 1.00 |

## sipht_1000@x100

| Policy | IGD | HV_jin | Imprecision | PIBI | HV_hi | front | rank |
|---|---|---|---|---|---|---|---|
| nsga2_mid_nb | 0.0139 ± 0.0038 | 0.7767 ± 0.0051 | 124.6 ± 1.8 | 2.011 ± 0.016 | 0.3502 ± 0.007 | 105 | 1.00 |
