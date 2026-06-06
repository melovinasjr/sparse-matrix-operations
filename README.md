# Sparse Matrix Operations

Coursework project for Data Structures.

This project implements sparse matrix conversion and transpose operations using a triplet representation. It includes a C backend and Java integration through JNI.

## Preview

![Sparse Matrix Operations preview](assets/preview.png)

## Coursework Note

Built as an academic project to practice sparse data representation, matrix operations, and cross-language integration.

## Features

- Dense matrix to triplet sparse representation
- Dense transpose
- Simple sparse transpose
- Fast sparse transpose
- JNI bridge between Java and C
- Build scripts for Windows and Unix-like environments

## Tech Stack

- C
- Java
- JNI
- Sparse matrix triplet format

## Build

Use the provided build script for your platform:

```bash
./build.sh
```

or on Windows:

```bat
build.bat
```

## Representation

Sparse matrices are stored in triplet format:

```text
[numRows, numCols, numTerms, row0, col0, val0, row1, col1, val1, ...]
```
