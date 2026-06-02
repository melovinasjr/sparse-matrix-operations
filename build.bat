@echo off
REM build.bat - Build on Windows
REM Prereqs: JDK in PATH, MinGW GCC in PATH

echo === Step 1: Compile Java ===
javac SparseMatrixApp.java

echo === Step 2: Generate JNI header ===
javac -h . SparseMatrixApp.java

echo === Step 3: Find Java home ===
FOR /F "tokens=2*" %%A IN ('reg query "HKLM\SOFTWARE\JavaSoft\Java Development Kit" /v CurrentVersion 2^>nul') DO SET JDK_VER=%%B
FOR /F "tokens=2*" %%A IN ('reg query "HKLM\SOFTWARE\JavaSoft\Java Development Kit\%JDK_VER%" /v JavaHome 2^>nul') DO SET JAVA_HOME=%%B
IF "%JAVA_HOME%"=="" (
    echo Could not detect JAVA_HOME automatically.
    echo Set JAVA_HOME manually and retry.
    exit /b 1
)
echo   JAVA_HOME = %JAVA_HOME%

echo === Step 4: Compile C DLL ===
gcc -shared -fPIC -O2 ^
    -I"%JAVA_HOME%\include" ^
    -I"%JAVA_HOME%\include\win32" ^
    -o SparseMatrixLib.dll ^
    SparseMatrix.c

echo.
echo === Build SUCCESS ===
echo   SparseMatrixLib.dll created.
echo.
echo Run with:
echo   java -Djava.library.path=. SparseMatrixApp
