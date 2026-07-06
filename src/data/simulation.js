// NASA C-MAPSS FD001 Sensor Metadata

export const SENSOR_NAMES = [
  's2','s3','s4','s7','s8','s9','s11','s12','s13','s14','s15','s17','s20','s21'
];

export const SENSOR_LABELS = {
  s2:  'Fan Inlet Temp (deg R)',
  s3:  'LPC Outlet Temp (deg R)',
  s4:  'HPC Outlet Temp (deg R)',
  s7:  'HPC Outlet Pressure (psia)',
  s8:  'Fan Speed (rpm)',
  s9:  'Core Speed (rpm)',
  s11: 'HPC Outlet Static Pres (psia)',
  s12: 'Fuel Flow Ratio (pps/psi)',
  s13: 'Corrected Fan Speed (rpm)',
  s14: 'Corrected Core Speed (rpm)',
  s15: 'Bypass Ratio',
  s17: 'Bleed Enthalpy',
  s20: 'HP Turbine Cool Air Flow (lbm/s)',
  s21: 'LP Turbine Cool Air Flow (lbm/s)',
};

export const SENSOR_RANGES = {
  s2:  [641.21, 644.53],
  s3:  [1583.18, 1596.28],
  s4:  [1406.92, 1421.97],
  s7:  [554.57, 558.33],
  s8:  [2387.91, 2388.13],
  s9:  [9052.54, 9055.94],
  s11: [47.23, 47.50],
  s12: [521.27, 522.90],
  s13: [2387.88, 2388.10],
  s14: [8132.16, 8140.44],
  s15: [8.3192, 8.4952],
  s17: [399.01, 403.09],
  s20: [23.3736, 23.4633],
  s21: [100.00, 100.00],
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
