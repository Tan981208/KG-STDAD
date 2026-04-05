# Data Layout

This repository does not ship raw datasets. This folder only documents the recommended local directory layout.

## Recommended Structure

```text
data/
|- swat/
|  \- SWaT_dataset.xlsx
|- smd/
|  |- train/
|  |  \- machine-1-1.txt
|  |- test/
|  |  \- machine-1-1.txt
|  \- test_label/
|     \- machine-1-1.txt
\- wcd/
   \- WCD.csv
```

## Notes

- `SWaT` and `SMD` should be downloaded from their official or authorized release channels.
- `WCD` is not redistributed in this repository. Use your own locally authorized copy if available.
- If local filenames differ from the examples above, pass the actual paths through command-line arguments.
