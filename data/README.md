# Data

Put the three NSL-KDD files here: `KDDTrain+.txt`, `KDDTest+.txt`, `KDDTest-21.txt`. They are not stored in the repository.

Download them from the project root (PowerShell):

```powershell
foreach ($f in "KDDTrain+.txt","KDDTest+.txt","KDDTest-21.txt") { Invoke-WebRequest "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/$f" -OutFile "data/$f" }
```

NSL-KDD: Tavallaee et al., "A detailed analysis of the KDD CUP 99 data set," IEEE CISDA 2009. Canadian Institute for Cybersecurity.
