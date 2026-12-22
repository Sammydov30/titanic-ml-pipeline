# Data

`titanic.csv` is the classic Titanic dataset (891 passengers), exported from
seaborn's built-in copy with just the columns this project uses:

```
survived, pclass, sex, age, sibsp, parch, fare, embarked
```

It is tiny (~55 KB) so it is committed here for reproducible CI and Docker
builds. For a real project with large data, you would **not** commit it —
store it in object storage or a data registry and document the download here.

Source: <https://github.com/mwaskom/seaborn-data> (`titanic.csv`).
