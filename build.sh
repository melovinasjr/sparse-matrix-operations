#!/usr/bin/env bash
# build.sh – Compile Java source and C JNI shared library
# Usage:  bash build.sh
# Prereqs: JDK (javac, javah/javac -h), GCC

set -e

echo "=== Step 1: Compile Java source ==="
javac SparseMatrixApp.java

echo "=== Step 2: Generate JNI header ==="
# javac -h works with JDK 8+; older JDKs use javah
javac -h . SparseMatrixApp.java 2>/dev/null || javah -jni SparseMatrixApp

echo "=== Step 3: Find Java include paths ==="
JAVA_HOME_GUESS=$(java -XshowSettings:all -version 2>&1 \
    | grep "java.home" | awk '{print $NF}')
# Remove trailing /jre if present
JAVA_HOME_GUESS="${JAVA_HOME_GUESS%/jre}"
echo "  Using JAVA_HOME: $JAVA_HOME_GUESS"

OS=$(uname -s)
if [ "$OS" = "Darwin" ]; then
    INC2="$JAVA_HOME_GUESS/include/darwin"
    LIBEXT="dylib"
    LIBFLAG="-dynamiclib"
else
    INC2="$JAVA_HOME_GUESS/include/linux"
    LIBEXT="so"
    LIBFLAG="-shared"
fi

INC1="$JAVA_HOME_GUESS/include"

echo "=== Step 4: Compile C shared library ==="
gcc $LIBFLAG -fPIC -O2 \
    -I"$INC1" -I"$INC2" \
    -o libSparseMatrixLib.$LIBEXT \
    SparseMatrix.c

echo ""
echo "=== Build SUCCESS ==="
echo "  libSparseMatrixLib.$LIBEXT  created."
echo ""
echo "Run with:"
echo "  java -Djava.library.path=. SparseMatrixApp"
