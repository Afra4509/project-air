# Feature Description

| Feature | Description |
|---------|-------------|
| ph | pH level of the water, normalized. Original in `ph_original` |
| turbidity_ntu | Turbidity in NTU, normalized. Original in `turbidity_ntu_original` |
| tds_ppm | Total Dissolved Solids in ppm, normalized. Original in `tds_ppm_original` |
| temperature_c | Temperature in Celsius, normalized. Original in `temperature_c_original` |
| water_level_cm | Water level in cm, normalized. Original in `water_level_cm_original` |
| acidity_score | Engineered feature: 0-100 score indicating proximity to neutral pH (7) |
| clarity_score | Engineered feature: 0-100 score indicating low turbidity |
| mineral_score | Engineered feature: 0-100 score indicating low TDS |
| water_quality_index | Engineered feature: Composite WQI score |
| risk_score | Engineered feature: Inverse of WQI |
| is_outlier | Boolean flag indicating if the record is a statistical outlier |
| classification | Target label (Excellent, Good, Fair, Poor, Dangerous) |
