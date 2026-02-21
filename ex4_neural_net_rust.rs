/*
╔══════════════════════════════════════════════════════════════╗
║  Exercise 4: Neural Network with Backpropagation (Rust)     ║
║  Topic: All — Linear Algebra + Calculus + Probability       ║
╚══════════════════════════════════════════════════════════════╝

📖 BACKGROUND
=============
นี่คือ Exercise ที่รวมทุกอย่างที่เรียนมา:
  - Matrix Multiplication (Linear Algebra)  → Forward pass
  - Chain Rule (Calculus)                   → Backpropagation
  - Softmax + Cross-Entropy (Probability)   → Output + Loss

Architecture:
  Input(2) → [W1, b1] → ReLU → [W2, b2] → Softmax → Cross-Entropy

📐 MATH (Forward Pass — ส่งข้อมูลผ่าน network)
================================================
  Z1 = X·W1 + b1           (Linear: Matrix Multiplication)
  A1 = ReLU(Z1)             (Activation: max(0, z))
  Z2 = A1·W2 + b2           (Linear: Matrix Multiplication)
  A2 = Softmax(Z2)          (Output: Probability)
  Loss = CrossEntropy(Y, A2) (วัดความผิดพลาด)

📐 MATH (Backward Pass — Chain Rule ย้อนกลับ)
===============================================
  dZ2 = A2 − Y              (Softmax + CE shortcut)
  dW2 = A1ᵀ · dZ2 / n       (Chain Rule: ∂Loss/∂W2)
  db2 = mean(dZ2)            (Chain Rule: ∂Loss/∂b2)
  dA1 = dZ2 · W2ᵀ           (Chain Rule: ส่ง error กลับ)
  dZ1 = dA1 ⊙ ReLU'(Z1)    (Chain Rule: ผ่าน activation)
  dW1 = Xᵀ · dZ1 / n        (Chain Rule: ∂Loss/∂W1)
  db1 = mean(dZ1)            (Chain Rule: ∂Loss/∂b1)

Update (Gradient Descent):
  W = W − lr × dW
  b = b − lr × db

🎯 EXERCISES
============
1. Implement matrix helpers (mat_mul, transpose, etc.)
2. Implement forward pass
3. Implement backward pass (backpropagation)
4. Train บน XOR dataset

🏃 HOW TO RUN
==============
cargo run --bin ex4_neural_net

🦀 RUST CONCEPTS ที่จะได้เรียน
===============================
1. struct              — เก็บข้อมูลรวมกัน (เหมือน class attributes ใน Python)
2. impl                — เพิ่ม methods ให้ struct (เหมือน class methods)
3. &mut self           — method ที่เปลี่ยนค่าใน struct ได้
4. .clone()            — deep copy (Python copy ให้อัตโนมัติ Rust ไม่ทำ)
5. Custom RNG          — สร้าง random เอง (ไม่ใช้ external crate)
*/

use std::f64::consts::{E, PI};


// ================================================================
// Part 1: Matrix Operations (จาก Exercise 1)
// ================================================================

/// Matrix multiplication A(m,n) × B(n,p) → C(m,p)
///
/// Triple nested loop — หัวใจของ Neural Network forward pass
/// ทุก layer = mat_mul ครั้งหนึ่ง
fn mat_mul(a: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let (m, n, p) = (a.len(), a[0].len(), b[0].len());
    let mut c = vec![vec![0.0; p]; m];
    for i in 0..m {
        for j in 0..p {
            for k in 0..n {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    c
}

/// Transpose: สลับแถว ↔ คอลัมน์
///
/// ใช้ใน backward pass: A1ᵀ, W2ᵀ, Xᵀ
fn mat_transpose(a: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let (m, n) = (a.len(), a[0].len());
    (0..n).map(|j| (0..m).map(|i| a[i][j]).collect()).collect()
}

/// Element-wise subtraction: A − B
///
/// ใช้ใน backward pass: dZ2 = A2 − Y
/// และใน update: W = W − lr × dW
fn mat_sub(a: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    a.iter().zip(b.iter())
        .map(|(ra, rb)| ra.iter().zip(rb.iter()).map(|(x, y)| x - y).collect())
        .collect()
}

/// Scalar × Matrix
///
/// ใช้ใน: dW = (1/n) × Aᵀ·dZ  และ  W -= lr × dW
fn scalar_mul(s: f64, a: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    a.iter().map(|r| r.iter().map(|x| s * x).collect()).collect()
}

/// Element-wise multiplication (Hadamard product): A ⊙ B
///
/// ⊙ ≠ matrix multiplication!
///   Matrix mul: แถว·คอลัมน์ (dot product)
///   Hadamard:   ตำแหน่งเดียวกัน × กัน
///
/// ใช้ใน: dZ1 = dA1 ⊙ ReLU'(Z1)
///   = gradient ผ่านเฉพาะจุดที่ ReLU เปิด (Z1 > 0)
fn elem_mul(a: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    a.iter().zip(b.iter())
        .map(|(ra, rb)| ra.iter().zip(rb.iter()).map(|(x, y)| x * y).collect())
        .collect()
}

/// Add bias vector b to each row of A (broadcasting)
///
/// เทียบกับ Python: [[A[i][j] + b[j] for j] for i]
/// ทำ broadcasting: b ขนาด (hidden_size,) บวกกับ A ทุกแถว
fn vec_add_to_rows(a: &Vec<Vec<f64>>, b: &Vec<f64>) -> Vec<Vec<f64>> {
    a.iter().map(|r| r.iter().zip(b.iter()).map(|(x, y)| x + y).collect()).collect()
}

/// Column mean: หาค่าเฉลี่ยของแต่ละคอลัมน์
///
/// ใช้หา db1, db2: เฉลี่ย gradient ทั้ง batch
fn col_mean(a: &Vec<Vec<f64>>) -> Vec<f64> {
    let (n, cols) = (a.len() as f64, a[0].len());
    let mut m = vec![0.0; cols];
    for row in a {
        for j in 0..cols {
            m[j] += row[j];
        }
    }
    m.iter().map(|x| x / n).collect()
}


// ================================================================
// Part 2: Activation Functions + Loss
// ================================================================

/// ReLU: max(0, x)
///
/// ทำไมต้องมี Activation Function?
///   ถ้าไม่มี: ทุก layer เป็นแค่ Linear transformation
///   หลาย layer ก็เหมือน 1 layer (A × B × C = D ยังเป็น linear อยู่ดี)
///   ReLU ทำให้ network เรียนรู้ non-linear patterns ได้ (เช่น XOR)
///
/// เทียบกับ Python:
///   Python: [[max(0, Z[i][j]) for j in ...] for i in ...]
///   Rust:   .map(|x| x.max(0.0))
fn relu(z: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    z.iter().map(|r| r.iter().map(|x| x.max(0.0)).collect()).collect()
}

/// ReLU derivative: 1 ถ้า x > 0, 0 ถ้า x ≤ 0
///
/// สำหรับ Backpropagation:
///   ถ้า x > 0 → derivative = 1 → ส่ง gradient ผ่าน (เปิด)
///   ถ้า x ≤ 0 → derivative = 0 → บล็อก gradient (ปิด)
///
/// เหมือนประตูน้ำ: เปิดให้ gradient ไหลผ่านเฉพาะจุดที่ ReLU เปิด
fn relu_deriv(z: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    z.iter().map(|r| r.iter().map(|x| if *x > 0.0 { 1.0 } else { 0.0 }).collect()).collect()
}

/// Softmax per row (batch)
///
/// แปลง raw scores → probability ทีละแถว (แต่ละตัวอย่างใน batch)
/// ดูรายละเอียดใน Exercise 3
fn softmax(z: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    z.iter().map(|row| {
        let max_z = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exp: Vec<f64> = row.iter().map(|x| E.powf(x - max_z)).collect();
        let sum: f64 = exp.iter().sum();
        exp.iter().map(|e| e / sum).collect()
    }).collect()
}

/// Cross-Entropy Loss เฉลี่ยทั้ง batch
///
/// Loss = −Σ yᵢ × ln(ŷᵢ + eps) / n
/// หารด้วย n เพราะเฉลี่ยทั้ง batch
/// ดูรายละเอียดใน Exercise 3
fn cross_entropy(y: &Vec<Vec<f64>>, yp: &Vec<Vec<f64>>) -> f64 {
    let (n, eps) = (y.len() as f64, 1e-15);
    let mut loss = 0.0;
    for i in 0..y.len() {
        for j in 0..y[0].len() {
            loss += -y[i][j] * (yp[i][j] + eps).ln();
        }
    }
    loss / n
}


// ================================================================
// Part 3: Neural Network
// ================================================================

/// 2-Layer Neural Network
///
/// เทียบกับ Python class NeuralNet:
///   Python: class NeuralNet: def __init__(self, ...):
///   Rust:   struct NeuralNet { ... } + impl NeuralNet { fn new(...) }
///
///   Python ใช้ class รวม data + methods
///   Rust แยก: struct = data, impl = methods
///
/// Weights:
///   w1, b1 = Layer 1 (input → hidden)
///   w2, b2 = Layer 2 (hidden → output)
///
/// Cached values (เก็บสำหรับ backward pass):
///   z1 = output ก่อน activation ของ Layer 1
///   a1 = output หลัง ReLU ของ Layer 1
///   a2 = output หลัง Softmax ของ Layer 2 (= prediction)
struct NeuralNet {
    w1: Vec<Vec<f64>>, b1: Vec<f64>,    // Layer 1 weights
    w2: Vec<Vec<f64>>, b2: Vec<f64>,    // Layer 2 weights
    z1: Vec<Vec<f64>>, a1: Vec<Vec<f64>>, a2: Vec<Vec<f64>>,  // Cached
}

/// Simple RNG (Random Number Generator)
///
/// ทำไมสร้างเอง?
///   Rust ไม่มี random ในตัว (Python มี random module)
///   ปกติใช้ crate "rand" แต่ exercise นี้ไม่ใช้ external crate
///   เลยสร้าง RNG ง่ายๆ แบบ xorshift เอง
///
/// ไม่ใช่ส่วนของ Neural Network — เป็นแค่ utility สำหรับ random weights
struct Rng { s: u64 }
impl Rng {
    fn new(seed: u64) -> Self { Rng { s: seed } }

    /// Xorshift: สร้างเลขสุ่มจาก bit manipulation
    fn next(&mut self) -> u64 {
        self.s ^= self.s << 13;
        self.s ^= self.s >> 7;
        self.s ^= self.s << 17;
        self.s
    }

    /// สุ่ม f64 ระหว่าง 0-1
    fn f64(&mut self) -> f64 { (self.next() as f64) / (u64::MAX as f64) }

    /// สุ่มจาก Normal Distribution (Box-Muller transform)
    /// ใช้สำหรับ Xavier initialization
    fn gauss(&mut self) -> f64 {
        let (u1, u2) = (self.f64().max(1e-15), self.f64());
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

impl NeuralNet {
    /// สร้าง network พร้อม Xavier initialization
    ///
    /// Xavier: scale = √(1/n_in)
    /// ทำให้ gradient ไม่ระเบิด (explode) หรือหายไป (vanish)
    ///
    /// เทียบกับ Python:
    ///   Python: random.gauss(0, s1)
    ///   Rust:   rng.gauss() * s1
    fn new(inp: usize, hid: usize, out: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let (s1, s2) = ((1.0 / inp as f64).sqrt(), (1.0 / hid as f64).sqrt());
        NeuralNet {
            w1: (0..inp).map(|_| (0..hid).map(|_| rng.gauss() * s1).collect()).collect(),
            b1: vec![0.0; hid],
            w2: (0..hid).map(|_| (0..out).map(|_| rng.gauss() * s2).collect()).collect(),
            b2: vec![0.0; out],
            z1: vec![], a1: vec![], a2: vec![],
        }
    }

    /// Forward Pass: ส่งข้อมูลผ่าน network
    ///
    /// ขั้น 1: Z1 = X·W1 + b1      (Linear: Matrix Multiplication + bias)
    /// ขั้น 2: A1 = ReLU(Z1)        (Non-linear activation)
    /// ขั้น 3: Z2 = A1·W2 + b2      (Linear: Matrix Multiplication + bias)
    /// ขั้น 4: A2 = Softmax(Z2)      (Output: Probability distribution)
    ///
    /// เก็บค่าระหว่างทาง (z1, a1, a2) สำหรับ backward pass
    ///
    /// &mut self = method นี้เปลี่ยนค่าใน struct (เก็บ cache)
    ///   เทียบ Python: self.Z1 = ... (เปลี่ยนได้เลย)
    ///   Rust: ต้องบอก &mut ถ้าจะเปลี่ยนค่า
    fn forward(&mut self, x: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
        // Layer 1: X → Hidden
        self.z1 = vec_add_to_rows(&mat_mul(x, &self.w1), &self.b1);
        self.a1 = relu(&self.z1);

        // Layer 2: Hidden → Output
        let z2 = vec_add_to_rows(&mat_mul(&self.a1, &self.w2), &self.b2);
        self.a2 = softmax(&z2);

        self.a2.clone()   // .clone() = deep copy (Rust ไม่ copy ให้อัตโนมัติเหมือน Python)
    }

    /// Backward Pass (Backpropagation): Chain Rule ย้อนกลับจาก Loss
    ///
    /// ทุกขั้นคือ Chain Rule: ∂Loss/∂W = ∂Loss/∂Z × ∂Z/∂W
    ///
    /// Layer 2 (output → hidden):
    ///   ขั้น 1: dZ2 = A2 − Y           ← Softmax+CE derivative (shortcut!)
    ///   ขั้น 2: dW2 = A1ᵀ · dZ2 / n    ← ∂Loss/∂W2
    ///   ขั้น 3: db2 = mean(dZ2)         ← ∂Loss/∂b2
    ///
    /// Layer 1 (hidden → input — ต้องส่ง error กลับผ่าน W2):
    ///   ขั้น 4: dA1 = dZ2 · W2ᵀ        ← Chain Rule: ส่ง error กลับ
    ///   ขั้น 5: dZ1 = dA1 ⊙ ReLU'(Z1)  ← Chain Rule: ผ่าน activation
    ///   ขั้น 6: dW1 = Xᵀ · dZ1 / n     ← ∂Loss/∂W1
    ///   ขั้น 7: db1 = mean(dZ1)         ← ∂Loss/∂b1
    ///
    /// Update (Gradient Descent):
    ///   ขั้น 8: W = W − lr × dW,  b = b − lr × db
    fn backward(&mut self, x: &Vec<Vec<f64>>, y: &Vec<Vec<f64>>, lr: f64) {
        let n = x.len() as f64;

        // ---- Layer 2 Gradients ----
        // ขั้น 1: dZ2 = A2 − Y
        //   Softmax + Cross-Entropy derivative shortcut:
        //   d(CE(Softmax(z)))/dz = Softmax(z) − y
        //   ไม่ต้องหา derivative แยกทีละตัว!
        let dz2 = mat_sub(&self.a2, y);

        // ขั้น 2: dW2 = A1ᵀ · dZ2 / n (เฉลี่ยทั้ง batch)
        let dw2 = scalar_mul(1.0 / n, &mat_mul(&mat_transpose(&self.a1), &dz2));

        // ขั้น 3: db2 = mean(dZ2) across batch
        let db2 = col_mean(&dz2);

        // ---- Layer 1 Gradients (Chain Rule ย้อนกลับ!) ----
        // ขั้น 4: dA1 = dZ2 · W2ᵀ (ส่ง error กลับผ่าน weights)
        let da1 = mat_mul(&dz2, &mat_transpose(&self.w2));

        // ขั้น 5: dZ1 = dA1 ⊙ ReLU'(Z1)
        //   ⊙ = element-wise multiply (Hadamard product)
        //   gradient ผ่านเฉพาะจุดที่ ReLU เปิด (Z1 > 0)
        let dz1 = elem_mul(&da1, &relu_deriv(&self.z1));

        // ขั้น 6: dW1 = Xᵀ · dZ1 / n
        let dw1 = scalar_mul(1.0 / n, &mat_mul(&mat_transpose(x), &dz1));

        // ขั้น 7: db1 = mean(dZ1)
        let db1 = col_mean(&dz1);

        // ---- ขั้น 8: Update Weights (Gradient Descent) ----
        //   W = W − lr × dW
        //   b = b − lr × db
        self.w2 = mat_sub(&self.w2, &scalar_mul(lr, &dw2));
        self.b2 = self.b2.iter().zip(db2.iter()).map(|(b, d)| b - lr * d).collect();
        self.w1 = mat_sub(&self.w1, &scalar_mul(lr, &dw1));
        self.b1 = self.b1.iter().zip(db1.iter()).map(|(b, d)| b - lr * d).collect();
    }

    /// คำนวณ accuracy
    ///
    /// เทียบกับ Python:
    ///   Python: row.index(max(row))       — หา index ของค่ามากสุด
    ///   Rust:   .enumerate().max_by(...)   — ต้อง enumerate + compare เอง
    ///
    ///   .enumerate()  = ได้ (index, value) คู่กัน
    ///   .max_by()     = หาตัวที่ใหญ่สุดตาม comparator
    ///   .partial_cmp() = เปรียบเทียบ f64 (ต้องใช้ partial เพราะ NaN)
    ///   .unwrap()     = ดึงค่าออก (panic ถ้า None)
    fn accuracy(&mut self, x: &Vec<Vec<f64>>, y: &Vec<Vec<f64>>) -> f64 {
        let pred = self.forward(x);
        let mut ok = 0;
        for i in 0..y.len() {
            // หา index ของค่ามากสุด (argmax)
            let p = pred[i].iter().enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            let t = y[i].iter().enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            if p == t { ok += 1; }
        }
        ok as f64 / y.len() as f64
    }

    /// Training Loop: Forward → Loss → Backward → Update → Repeat
    ///
    /// เหมือน Python เป๊ะ แต่ Rust ต้อง borrow ถูกต้อง
    fn train(&mut self, x: &Vec<Vec<f64>>, y: &Vec<Vec<f64>>, lr: f64, epochs: usize, every: usize) {
        for e in 0..=epochs {
            let pred = self.forward(x);
            let loss = cross_entropy(y, &pred);
            if e % every == 0 || e == epochs {
                let acc = self.accuracy(x, y);
                println!("  Epoch {:>4}: Loss={:.4}, Acc={:.0}%", e, loss, acc * 100.0);
            }
            self.backward(x, y, lr);
        }
    }
}


// ================================================================
// Tests
// ================================================================

fn main() {
    println!("{}", "=".repeat(60));
    println!("  Exercise 4: Neural Network (Rust)");
    println!("  Input(2) → Hidden(4, ReLU) → Output(2, Softmax)");
    println!("{}", "=".repeat(60));

    // --- Test 1: XOR Problem ---
    // XOR เป็น non-linear problem ที่ต้องมีอย่างน้อย 1 hidden layer
    // (0,0)→0  (0,1)→1  (1,0)→1  (1,1)→0
    println!("\n--- Test 1: XOR ---");
    println!("  (0,0)→0  (0,1)→1  (1,0)→1  (1,1)→0\n");

    let x = vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]];
    let y = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.0, 1.0], vec![1.0, 0.0]]; // one-hot

    let mut nn = NeuralNet::new(2, 4, 2, 42);
    nn.train(&x, &y, 1.0, 1000, 200);

    // แสดง predictions
    println!("\n  Predictions:");
    let preds = nn.forward(&x);
    for i in 0..x.len() {
        let p = preds[i].iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        let t = y[i].iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        println!("    {:?} → pred={} (prob={:.3}) true={} {}",
            x[i], p, preds[i][p], t, if p == t { "✅" } else { "❌" });
    }

    // --- Test 2: Loss ลดลงจริง ---
    // ถ้า backpropagation ถูกต้อง Loss ต้องลดลงทุกรอบ
    println!("\n--- Test 2: Loss ลดลงจริง ---");
    let mut nn2 = NeuralNet::new(2, 3, 2, 99);
    let l0 = cross_entropy(&y, &nn2.forward(&x));
    for _ in 0..10 {
        nn2.forward(&x);
        nn2.backward(&x, &y, 0.5);
    }
    let l1 = cross_entropy(&y, &nn2.forward(&x));
    println!("  Before: {:.4}", l0);
    println!("  After:  {:.4}", l1);
    assert!(l1 < l0);
    println!("  ✅ Loss decreased!");

    println!("\n{}", "=".repeat(60));
    println!("  All tests passed! 🎉");
    println!("{}", "=".repeat(60));
}
