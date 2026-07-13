// NASA C-MAPSS sensor metadata

export const SENSOR_NAMES = [
  's2','s3','s4','s7','s8','s9','s11','s12','s13','s14','s15','s17','s20','s21'
];

export const ALL_SENSOR_NAMES = Array.from({ length: 21 }, (_, index) => `s${index + 1}`);

export const DATASET_SENSOR_NAMES = {
  FD001: SENSOR_NAMES,
  FD002: ALL_SENSOR_NAMES,
  FD003: ['s2','s3','s4','s6','s7','s8','s9','s10','s11','s12','s13','s14','s15','s17','s20','s21'],
  FD004: ALL_SENSOR_NAMES,
};

export const getDatasetSensors = (dataset = 'FD001') => DATASET_SENSOR_NAMES[dataset] ?? SENSOR_NAMES;

export const SENSOR_LABELS = {
  s1:  'Total Temp at Fan Inlet (deg R)',
  s2:  'Fan Inlet Temp (deg R)',
  s3:  'LPC Outlet Temp (deg R)',
  s4:  'HPC Outlet Temp (deg R)',
  s5:  'Physical Fan Speed (rpm)',
  s6:  'Engine Pressure Ratio',
  s7:  'HPC Outlet Pressure (psia)',
  s8:  'Fan Speed (rpm)',
  s9:  'Core Speed (rpm)',
  s10: 'Engine Pressure Ratio',
  s11: 'HPC Outlet Static Pres (psia)',
  s12: 'Fuel Flow Ratio (pps/psi)',
  s13: 'Corrected Fan Speed (rpm)',
  s14: 'Corrected Core Speed (rpm)',
  s15: 'Bypass Ratio',
  s16: 'Burner Fuel-Air Ratio',
  s17: 'Bleed Enthalpy',
  s18: 'Required Fan Speed (rpm)',
  s19: 'Required Fan Conversion Speed',
  s20: 'HP Turbine Cool Air Flow (lbm/s)',
  s21: 'LP Turbine Cool Air Flow (lbm/s)',
};

export const SENSOR_RANGES = {
  s1:  [445.00, 518.67],
  s2:  [535.48, 645.11],
  s3:  [1242.67, 1616.91],
  s4:  [1023.77, 1441.49],
  s5:  [3.91, 14.62],
  s6:  [5.67, 21.61],
  s7:  [136.17, 570.81],
  s8:  [1914.72, 2388.64],
  s9:  [7984.51, 9244.59],
  s10: [0.93, 1.32],
  s11: [36.04, 48.53],
  s12: [128.31, 537.49],
  s13: [2027.57, 2390.49],
  s14: [7845.78, 8293.72],
  s15: [8.1563, 11.0669],
  s16: [0.02, 0.03],
  s17: [302.00, 400.00],
  s18: [1915.00, 2388.00],
  s19: [84.93, 100.00],
  s20: [10.16, 39.89],
  s21: [6.0105, 23.9505],
};

// Which sensors map to which engine component
export const COMPONENT_SENSORS = {
  fan:    ['s2', 's3'],
  lpc:    ['s4', 's7'],
  hpc:    ['s8', 's9'],
  combustor: ['s11', 's12'],
  hpt:    ['s13', 's14'],
  lpt:    ['s15', 's17'],
  exhaust:['s20', 's21'],
};

export const COMPONENT_LABELS = {
  fan:     'Fan / Inlet',
  lpc:     'Low Pressure Compressor',
  hpc:     'High Pressure Compressor',
  combustor:'Combustion Chamber',
  hpt:     'High Pressure Turbine',
  lpt:     'Low Pressure Turbine',
  exhaust: 'Exhaust / Nozzle',
};
