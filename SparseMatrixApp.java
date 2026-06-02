import javax.swing.*;
import javax.swing.border.*;
import java.awt.*;
import java.awt.event.*;
import java.util.*;
import java.text.DecimalFormat;

/**
 * Lab 4 - Sparse Matrix Application
 * Java GUI with JNI interface to C backend for sparse matrix operations.
 *
 * Triplet format used across JNI boundary (flat int array):
 *   [numRows, numCols, numTerms, row0, col0, val0, row1, col1, val1, ...]
 *   Length = 3 + 3 * numTerms
 */
public class SparseMatrixApp extends JFrame {

    // ── Native library ────────────────────────────────────────────────────────
    static {
        try {
            System.loadLibrary("SparseMatrixLib");
        } catch (UnsatisfiedLinkError e) {
            System.err.println("[WARNING] Native library not found: " + e.getMessage());
            System.err.println("Build with build.sh first, then run with run.sh.");
        }
    }

    // ── JNI Native method declarations ────────────────────────────────────────
    /** Convert flat n×n dense matrix (row-major) to sparse triplet array. */
    private native int[] convertToTripletNative(int[] flatMatrix, int rows, int cols);

    /** Transpose an n×n dense matrix. Returns flat n×n array. */
    private native int[] transposeDenseNative(int[] flatMatrix, int n);

    /** Transpose a sparse matrix using simple column-scan O(cols*terms). Returns triplet. */
    private native int[] transposeSparseNative(int[] triplet);

    /** Transpose a sparse matrix using fast O(cols+terms) method. Returns triplet. */
    private native int[] fastTransposeNative(int[] triplet);

    /** Add two same-size sparse matrices. Returns result triplet. */
    private native int[] addSparseNative(int[] t1, int[] t2);

    /** Subtract two same-size sparse matrices. Returns result triplet. */
    private native int[] subtractSparseNative(int[] t1, int[] t2);

    /** Multiply two n×n dense matrices. Returns flat n×n array. */
    private native int[] multiplyDenseNative(int[] flatA, int[] flatB, int n);

    /** Multiply two sparse matrices. Returns result triplet. */
    private native int[] multiplySparseNative(int[] t1, int[] t2);

    /**
     * Run benchmarks for a given n, density, and number of iterations.
     * Returns long[6]: [transposeDenseNs, transposeSparseNs,
     *                   addDenseNs, addSparseNs,
     *                   mulDenseNs, mulSparseNs]  (all averages over iterations)
     */
    private native long[] benchmarkNative(int n, double density, int iterations);

    // ── GUI Components ────────────────────────────────────────────────────────
    private JTextField sizeField, densityField;
    private JTextArea matrix1Area, sparse1Area, matrix2Area, sparse2Area, resultArea;
    private JLabel statusLabel, timingLabel;
    private JPanel timingPanel;

    // ── Application State ─────────────────────────────────────────────────────
    private int[][] matrix1, matrix2;   // 2D dense matrices
    private int[]   flatMatrix1, flatMatrix2;   // flat (row-major) forms
    private int[]   triplet1,    triplet2;      // sparse triplet forms
    private int     n         = 10;
    private double  density   = 0.3;

    // ── Constructor ───────────────────────────────────────────────────────────
    public SparseMatrixApp() {
        super("Sparse Matrix Generator");
        initGUI();
        setSize(1400, 900);
        setMinimumSize(new Dimension(900, 600));
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setLocationRelativeTo(null);
        setVisible(true);
    }

    // ── GUI Initialisation ────────────────────────────────────────────────────
    private void initGUI() {
        setLayout(new BorderLayout(4, 4));

        // ── North: controls ──────────────────────────────────────────────
        JPanel north = new JPanel(new GridLayout(2, 1, 2, 2));
        north.setBorder(BorderFactory.createEmptyBorder(4, 4, 2, 4));

        // Row 1: size, density, Gen1, Gen2, Add, Subtract
        JPanel row1 = new JPanel(new FlowLayout(FlowLayout.LEFT, 6, 2));
        row1.add(new JLabel("Enter matrix size (n):"));
        sizeField = new JTextField("10", 5);
        row1.add(sizeField);
        row1.add(new JLabel("Enter density (0 to 1):"));
        densityField = new JTextField("0.3", 5);
        row1.add(densityField);
        row1.add(makeButton("Generate Matrix 1", e -> generateMatrix(1)));
        row1.add(makeButton("Generate Matrix 2", e -> generateMatrix(2)));
        row1.add(makeButton("Add Matrices",       e -> performAdd()));
        row1.add(makeButton("Subtract Matrices",  e -> performSubtract()));

        // Row 2: Multiply (Traditional), Multiply (Sparse), Transpose2 (Sparse), Transpose2 (Original)
        JPanel row2 = new JPanel(new FlowLayout(FlowLayout.LEFT, 6, 2));
        row2.add(makeButton("Multiply Matrices (Traditional)", e -> performMultiply(false)));
        row2.add(makeButton("Multiply Matrices (Sparse)",      e -> performMultiply(true)));
        row2.add(makeButton("Transpose Matrix 2 (Sparse)",     e -> performTranspose(true)));
        row2.add(makeButton("Transpose Matrix 2 (Original)",   e -> performTranspose(false)));
        row2.add(makeButton("Run Benchmarks",                  e -> runBenchmarks()));

        north.add(row1);
        north.add(row2);
        add(north, BorderLayout.NORTH);

        // ── Status label ──────────────────────────────────────────────────
        statusLabel = new JLabel(" ", JLabel.CENTER);
        statusLabel.setFont(statusLabel.getFont().deriveFont(Font.BOLD, 13f));
        statusLabel.setForeground(new Color(180, 30, 30));
        statusLabel.setBorder(BorderFactory.createEmptyBorder(2, 4, 2, 4));
        add(statusLabel, BorderLayout.AFTER_LAST_LINE);

        // ── Centre: 4-quadrant matrix display ────────────────────────────
        JSplitPane hSplit = new JSplitPane(JSplitPane.VERTICAL_SPLIT,
            createTopPanel(), createBottomPanel());
        hSplit.setResizeWeight(0.5);
        hSplit.setDividerSize(4);

        // ── South: result + timing ────────────────────────────────────────
        JPanel south = new JPanel(new BorderLayout(4, 4));

        resultArea = new JTextArea(6, 60);
        resultArea.setEditable(false);
        resultArea.setFont(new Font(Font.MONOSPACED, Font.PLAIN, 11));
        JScrollPane resultScroll = new JScrollPane(resultArea);
        resultScroll.setBorder(titledBorder("Operation Result"));

        timingLabel = new JLabel(" ");
        timingLabel.setFont(new Font(Font.MONOSPACED, Font.BOLD, 12));
        timingLabel.setBorder(BorderFactory.createEmptyBorder(4, 8, 4, 8));

        timingPanel = new JPanel(new BorderLayout());
        timingPanel.add(timingLabel, BorderLayout.WEST);
        timingPanel.setBorder(titledBorder("Timing"));

        south.add(resultScroll, BorderLayout.CENTER);
        south.add(timingPanel,  BorderLayout.SOUTH);
        south.setBorder(BorderFactory.createEmptyBorder(2, 4, 4, 4));

        // Combine centre + south
        JSplitPane mainSplit = new JSplitPane(JSplitPane.VERTICAL_SPLIT, hSplit, south);
        mainSplit.setResizeWeight(0.65);
        mainSplit.setDividerSize(4);
        add(mainSplit, BorderLayout.CENTER);
    }

    private JPanel createTopPanel() {
        JPanel p = new JPanel(new GridLayout(1, 2, 4, 0));
        matrix1Area = makeMonoArea();
        sparse1Area = makeMonoArea();
        p.add(scrolled(matrix1Area, "Matrix 1 (Dense)"));
        p.add(scrolled(sparse1Area, "Matrix 1 Sparse Representation (row, col, value)"));
        p.setBorder(BorderFactory.createEmptyBorder(4, 4, 2, 4));
        return p;
    }

    private JPanel createBottomPanel() {
        JPanel p = new JPanel(new GridLayout(1, 2, 4, 0));
        matrix2Area = makeMonoArea();
        sparse2Area = makeMonoArea();
        p.add(scrolled(matrix2Area, "Matrix 2 (Dense)"));
        p.add(scrolled(sparse2Area, "Matrix 2 Sparse Representation (row, col, value)"));
        p.setBorder(BorderFactory.createEmptyBorder(2, 4, 4, 4));
        return p;
    }

    // ── Helpers ───────────────────────────────────────────────────────────────
    private JButton makeButton(String label, ActionListener al) {
        JButton b = new JButton(label);
        b.addActionListener(al);
        return b;
    }

    private JTextArea makeMonoArea() {
        JTextArea a = new JTextArea();
        a.setEditable(false);
        a.setFont(new Font(Font.MONOSPACED, Font.PLAIN, 11));
        return a;
    }

    private JScrollPane scrolled(JTextArea area, String title) {
        JScrollPane sp = new JScrollPane(area);
        sp.setBorder(titledBorder(title));
        return sp;
    }

    private TitledBorder titledBorder(String title) {
        return BorderFactory.createTitledBorder(
            BorderFactory.createLineBorder(new Color(100, 120, 180), 1), title);
    }

    private void setStatus(String msg) { statusLabel.setText(msg); }

    // ── Matrix generation ─────────────────────────────────────────────────────
    private void generateMatrix(int which) {
        try {
            n       = Integer.parseInt(sizeField.getText().trim());
            density = Double.parseDouble(densityField.getText().trim());
            if (n <= 0 || n > 5000)  { setStatus("Size must be 1–5000."); return; }
            if (density < 0 || density > 1) { setStatus("Density must be 0–1."); return; }
        } catch (NumberFormatException ex) {
            setStatus("Invalid size or density."); return;
        }

        int[][] mat = randomMatrix(n, n, density);

        if (which == 1) {
            matrix1    = mat;
            flatMatrix1 = flatten(mat);
            triplet1    = convertToTripletNative(flatMatrix1, n, n);
            displayMatrix(mat, matrix1Area);
            displayTriplet(triplet1, sparse1Area);
        } else {
            matrix2    = mat;
            flatMatrix2 = flatten(mat);
            triplet2    = convertToTripletNative(flatMatrix2, n, n);
            displayMatrix(mat, matrix2Area);
            displayTriplet(triplet2, sparse2Area);
        }
        setStatus(" ");
    }

    // ── Operations ────────────────────────────────────────────────────────────
    private void performAdd() {
        if (!checkBothMatrices()) return;
        if (!sameDimensions()) { setStatus("大小不一致，無法相加或相減！"); return; }
        int[] result = addSparseNative(triplet1, triplet2);
        setStatus(" ");
        resultArea.setText("Add Matrices Result - Sparse Representation (row, col, value):\n" + tripletToString(result));
    }

    private void performSubtract() {
        if (!checkBothMatrices()) return;
        if (!sameDimensions()) { setStatus("大小不一致，無法相加或相減！"); return; }
        int[] result = subtractSparseNative(triplet1, triplet2);
        setStatus(" ");
        resultArea.setText("Subtract Matrices Result - Sparse Representation (row, col, value):\n" + tripletToString(result));
    }

    private void performMultiply(boolean sparse) {
        if (!checkBothMatrices()) return;
        if (!sameDimensions()) { setStatus("Dimension mismatch for multiplication."); return; }
        long t0 = System.nanoTime();
        String label;
        String content;
        if (sparse) {
            int[] result = multiplySparseNative(triplet1, triplet2);
            long elapsed = System.nanoTime() - t0;
            label   = "Sparse Multiply Execution Time: " + elapsed + " ns";
            content = "Multiply (Sparse) Result:\n" + tripletToString(result);
        } else {
            int[] result = multiplyDenseNative(flatMatrix1, flatMatrix2, n);
            long elapsed = System.nanoTime() - t0;
            label   = "Traditional Multiply Execution Time: " + elapsed + " ns";
            content = "Multiply (Traditional) Result:\n" + flatToString(result, n);
        }
        timingLabel.setText(label);
        resultArea.setText(content);
        setStatus(" ");
    }

    private void performTranspose(boolean sparse) {
        if (matrix2 == null) { setStatus("Generate Matrix 2 first."); return; }
        long t0 = System.nanoTime();
        String label, content;
        if (sparse) {
            int[] result = fastTransposeNative(triplet2);
            long elapsed = System.nanoTime() - t0;
            label   = "Sparse Transpose Execution Time: " + elapsed + " ns";
            content = "Transpose Matrix 2 (Fast Sparse) Result:\n" + tripletToString(result);
        } else {
            int[] result = transposeDenseNative(flatMatrix2, n);
            long elapsed = System.nanoTime() - t0;
            label   = "Original Transpose Execution Time: " + elapsed + " ns";
            content = "Transpose Matrix 2 (Original Dense) Result:\n" + flatToString(result, n);
        }
        timingLabel.setText(label);
        resultArea.setText(content);
        setStatus(" ");
    }

    private void runBenchmarks() {
        int[] sizes      = {10, 100, 1000, 3000};
        double benchDens = density;
        int iters        = 20;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format("%-8s | %-14s | %-14s | %-12s | %-12s | %-14s | %-14s%n",
            "Size", "TransDense(ms)", "TransSparse(ms)",
            "AddDense(ms)", "AddSparse(ms)",
            "MulDense(ms)",  "MulSparse(ms)"));
        sb.append("-".repeat(100)).append("\n");

        DecimalFormat df = new DecimalFormat("0.000");

        for (int sz : sizes) {
            setStatus("Benchmarking " + sz + "×" + sz + "…  (may take a moment)");
            statusLabel.paintImmediately(statusLabel.getBounds());

            long[] times = benchmarkNative(sz, benchDens, iters);
            // times = [transposeDenseNs, transposeSparseNs, addDenseNs, addSparseNs, mulDenseNs, mulSparseNs]
            sb.append(String.format("%-8d | %-14s | %-14s | %-12s | %-12s | %-14s | %-14s%n",
                sz,
                df.format(times[0] / 1_000_000.0),
                df.format(times[1] / 1_000_000.0),
                df.format(times[2] / 1_000_000.0),
                df.format(times[3] / 1_000_000.0),
                times[4] < 0 ? "N/A(timeout)" : df.format(times[4] / 1_000_000.0),
                df.format(times[5] / 1_000_000.0)));
        }
        resultArea.setText("=== Benchmark Results (density=" + benchDens + ", iterations=" + iters + ") ===\n\n" + sb);
        timingLabel.setText("Benchmarks complete. See result area.");
        setStatus(" ");
    }

    // ── Data helpers ──────────────────────────────────────────────────────────
    private int[][] randomMatrix(int rows, int cols, double density) {
        Random rng = new Random();
        int[][] m = new int[rows][cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                if (rng.nextDouble() < density)
                    m[i][j] = rng.nextInt(10) + 1;   // 1–10
        return m;
    }

    private int[] flatten(int[][] m) {
        int r = m.length, c = m[0].length;
        int[] flat = new int[r * c];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                flat[i * c + j] = m[i][j];
        return flat;
    }

    private void displayMatrix(int[][] m, JTextArea area) {
        StringBuilder sb = new StringBuilder();
        for (int[] row : m) {
            for (int v : row) sb.append(String.format("%4d", v));
            sb.append("\n");
        }
        area.setText(sb.toString());
        area.setCaretPosition(0);
    }

    private void displayTriplet(int[] t, JTextArea area) {
        area.setText("Sparse Matrix Representation (row, col, value):\n" + tripletToString(t));
        area.setCaretPosition(0);
    }

    private String tripletToString(int[] t) {
        if (t == null || t.length < 3) return "(empty)";
        int terms = t[2];
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < terms; i++) {
            int base = 3 + i * 3;
            sb.append("(").append(t[base]).append(", ").append(t[base+1]).append(", ").append(t[base+2]).append(")\n");
        }
        return sb.length() == 0 ? "(no non-zero elements)" : sb.toString();
    }

    private String flatToString(int[] flat, int size) {
        if (flat == null) return "(null)";
        StringBuilder sb = new StringBuilder();
        // Print only first 20 rows max
        int printRows = Math.min(size, 20);
        for (int i = 0; i < printRows; i++) {
            for (int j = 0; j < size; j++)
                sb.append(String.format("%5d", flat[i * size + j]));
            sb.append("\n");
        }
        if (size > 20) sb.append("... (").append(size - 20).append(" more rows)\n");
        return sb.toString();
    }

    private boolean checkBothMatrices() {
        if (matrix1 == null) { setStatus("Generate Matrix 1 first."); return false; }
        if (matrix2 == null) { setStatus("Generate Matrix 2 first."); return false; }
        return true;
    }

    private boolean sameDimensions() {
        return matrix1 != null && matrix2 != null &&
               matrix1.length == matrix2.length && matrix1[0].length == matrix2[0].length;
    }

    // ── Entry Point ───────────────────────────────────────────────────────────
    public static void main(String[] args) {
        SwingUtilities.invokeLater(SparseMatrixApp::new);
    }
}
