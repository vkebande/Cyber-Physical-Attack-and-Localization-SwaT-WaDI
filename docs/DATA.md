# Dataset access and expected inputs

## Important

SWaT and WADI data are not included in this repository. Obtain the datasets from their official custodians and comply with their terms of access and use.

## SWaT

The workflow expects the official SWaT normal-operation data, attack-period data, and attack-description workbook. During reconciliation, the implementation retains 50 final model variables from 51 recorded process variables and represents 37 detection events, including one embedded-label event without an official component target.

Recommended local layout:

```text
data/
└── swat/
    ├── normal/
    ├── attack/
    └── metadata/
```

The final SWaT autoencoder architecture is `50-32-16-8-16-32-50`.

## WADI

The workflow expects the official WADI normal-operation file, attack-period file, and attack-description workbook. Four entirely missing variables are removed, leaving 123 final model variables and 15 reconstructed official attack events.

Recommended local layout:

```text
data/
└── wadi/
    ├── normal/
    ├── attack/
    └── metadata/
```

The final WADI autoencoder architecture is `123-64-24-64-123`.

## Path configuration

The archived notebook uses Google Colab upload cells because the experiments were originally executed in Colab. For local execution, replace those upload cells with `pathlib.Path` references to the directories above. Do not commit raw datasets, access credentials, or custodian-provided archives.

