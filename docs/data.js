// Paper v1, supplementary tables S1–S9 and S12. Rows retain the reported precision.
// Each row contains the metric values in order for each successive test split.
const kinetics = {
  splits: ['100%', '99%', '80%', '60%', '40%'],
  metrics: ['R²', 'MAE'],
  splitLabel: 'Maximum sequence identity',
  page: 29
};
const benchmarks = [
  {
    ...kinetics, group: 'Kinetics', name: 'Turnover number', symbol: 'kcat', table: 'S1',
    dataset: 'CatPred-DB', rows: {
      OmniESI: [0.638,0.670, 0.409,0.956, 0.401,0.989, 0.356,1.062, 0.342,1.142],
      CatPred: [0.602,0.714, 0.404,0.987, 0.383,1.029, 0.355,1.124, 0.365,1.131],
      UniKP: [0.591,0.737, 0.372,1.043, 0.349,1.071, 0.302,1.179, 0.260,1.189],
      DLKcat: [0.239,1.465, 0.117,1.523, 0.108,1.518, 0.085,1.583, 0.102,1.556]
    }
  },
  {
    ...kinetics, group: 'Kinetics', name: 'Michaelis constant', symbol: 'Km', table: 'S2',
    dataset: 'CatPred-DB', rows: {
      OmniESI: [0.654,0.541, 0.541,0.639, 0.549,0.655, 0.534,0.694, 0.472,0.765],
      CatPred: [0.642,0.558, 0.533,0.653, 0.540,0.665, 0.539,0.693, 0.475,0.771],
      UniKP: [0.594,0.606, 0.493,0.688, 0.496,0.708, 0.499,0.731, 0.449,0.800],
      DLKcat: [0.440,1.229, 0.383,1.261, 0.392,1.259, 0.397,1.280, 0.353,1.291]
    }
  },
  {
    ...kinetics, group: 'Kinetics', name: 'Inhibition constant', symbol: 'Ki', table: 'S3',
    dataset: 'CatPred-DB', rows: {
      OmniESI: [0.663,0.834, 0.543,0.932, 0.465,0.982, 0.463,0.987, 0.445,1.019],
      CatPred: [0.632,0.876, 0.473,0.988, 0.388,1.036, 0.362,1.036, 0.401,1.029],
      UniKP: [0.600,0.937, 0.443,1.059, 0.359,1.115, 0.345,1.103, 0.400,1.074],
      DLKcat: [0.508,1.977, 0.348,1.708, 0.237,1.626, 0.260,1.604, 0.298,1.621]
    }
  },
  {
    group: 'Pairing', name: 'Enzyme–substrate pairing', table: 'S4–S5', page: 30,
    dataset: 'ESP-DB', splits: ['Overall', '0–40%', '40–60%', '60–80%'],
    splitLabel: 'Sequence identity interval', metrics: ['MCC','AUROC','Accuracy'], rows: {
      OmniESI: [0.859,0.972,0.946, 0.761,0.948,0.910, 0.899,0.977,0.961, 0.914,0.987,0.967],
      ESP: [0.780,0.956,0.915, 0.720,0.930,0.890, 0.830,0.970,0.930, 0.880,0.990,0.950]
    }
  },
  {
    group: 'Active sites', name: 'Active site annotation', table: 'S6–S8', page: 31,
    dataset: 'SwissProt E-RXN ASA', splits: ['Overall', '0–40%', '40–50%', '50–60%', '60–70%', '70–80%'],
    splitLabel: 'Sequence identity interval', metrics: ['F1','MCC'], rows: {
      OmniESI: [0.827,0.823, 0.695,0.692, 0.826,0.820, 0.907,0.904, 0.933,0.931, 0.954,0.953],
      'EasIFA-ESM': [0.792,0.801, 0.654,0.671, 0.836,0.843, 0.892,0.894, 0.923,0.928, 0.915,0.919],
      'EasIFA-SaProt': [0.787,0.797, 0.661,0.679, 0.804,0.810, 0.902,0.904, 0.892,0.898, 0.916,0.922],
      BLASTp: [0.704,0.709, 0.509,0.516, 0.743,0.747, 0.840,0.840, 0.882,0.885, 0.923,0.927],
      AEGAN: [0.222,0.245, 0.229,0.252, 0.206,0.225, 0.219,0.242, 0.227,0.248, 0.218,0.249],
      'Schrödinger SiteMap': [0.122,0.110, 0.114,0.101, 0.125,0.110, 0.135,0.122, 0.130,0.118, 0.123,0.117]
    }
  },
  {
    group: 'Mutational effects', name: 'Single-point mutational effects', table: 'S9', page: 32,
    dataset: 'Single-point test set', splits: ['Overall'],
    metrics: ['MCC','AUPRC','AUROC','Accuracy','F1'], rows: {
      OmniESI: [0.752,0.928,0.898,0.861,0.839],
      UniKP: [0.000,0.594,0.679,0.500,0.500]
    }
  },
  {
    ...kinetics, group: 'Ablation', name: 'Turnover number', symbol: 'kcat', table: 'S12', page: 33,
    dataset: 'CatPred-DB', rows: {
      OmniESI: [0.638,0.670, 0.409,0.956, 0.401,0.989, 0.356,1.062, 0.342,1.142],
      'BCFM only': [0.624,0.693, 0.375,0.996, 0.357,1.035, 0.319,1.132, 0.287,1.190],
      'CCFM only': [0.613,0.698, 0.352,1.024, 0.340,1.059, 0.313,1.156, 0.246,1.219],
      Baseline: [0.572,0.764, 0.344,1.023, 0.327,1.057, 0.301,1.145, 0.237,1.211]
    }
  }
];
