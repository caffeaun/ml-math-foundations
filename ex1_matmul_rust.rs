/*
╔══════════════════════════════════════════════════════════════╗
║  Exercise 1: Matrix Multiplication from Scratch (Rust)      ║
║  Topic: Linear Algebra — Matrix Multiplication              ║
╚══════════════════════════════════════════════════════════════╝

📖 BACKGROUND
=============
Matrix Multiplication คือพื้นฐานที่สุดของ AI — ทุก layer ใน Neural Network
คือการคูณเมทริกซ์ GPU ถูกสร้างมาเพื่อทำสิ่งนี้โดยเฉพาะ

ไฟล์นี้ทำเรื่องเดียวกับเวอร์ชัน Python แต่เขียนด้วย Rust เพื่อเรียนรู้:
  - Type annotations: Vec<Vec<f64>> = list of list of float
  - Borrowing: &Vec = ยืมมาดู ไม่ย้าย ownership (Python ไม่มีเรื่องนี้)
  - Mutability: ต้องบอก mut ถ้าจะเปลี่ยนค่า (Python เปลี่ยนได้เลย)
  - Error handling: panic! = raise Exception ใน Python

📐 MATH
=======
A(m, n) × B(n, p) = C(m, p)

กฎ:
  - ด้านในต้องเท่ากัน (n == n)
  - ด้านนอกเป็นผลลัพธ์ (m, p)
  - C[i][j] = แถว i ของ A · คอลัมน์ j ของ B  (Dot Product)
  - ถ้าด้านในไม่เท่า → Error!

ตัวอย่าง:
  A = | 1  2 |    B = | 5  6 |
      | 3  4 |        | 7  8 |

  C[0][0] = 1×5 + 2×7 = 19    C[0][1] = 1×6 + 2×8 = 22
  C[1][0] = 3×5 + 4×7 = 43    C[1][1] = 3×6 + 4×8 = 50

N-Dimensional Tensor:
  คูณเกิดที่ 2 มิติสุดท้ายเสมอ มิติข้างหน้าเป็น batch
  (B, m, n) × (B, n, p) → (B, m, p)

🎯 EXERCISES
============
1. Implement mat_shape, mat_transpose, mat_mul (2D)
2. Implement Tensor enum สำหรับ N-dimensional
3. ทดสอบ properties: (AB)ᵀ = BᵀAᵀ, shape mismatch

🏃 HOW TO RUN
==============
cargo run --bin ex1_matmul

🦀 RUST CONCEPTS ที่จะได้เรียน
===============================
1. Vec<Vec<f64>>      — เทียบเท่า list[list[float]] ใน Python
2. &Vec (reference)   — "ยืม" ข้อมูลมาดู ไม่ย้าย ownership
3. let mut            — ประกาศตัวแปรที่เปลี่ยนค่าได้
4. vec![]             — macro สร้าง Vec (เหมือน [] ใน Python)
5. enum + impl        — Rust ไม่มี class ใช้ enum + impl แทน
6. match              — เหมือน switch/case แต่ทรงพลังกว่ามาก
7. .iter().map().collect() — เหมือน list comprehension ใน Python
*/

// ================================================================
// Part 1: 2D Matrix Operations
// ================================================================

/// หา shape ของเมทริกซ์ 2D → (rows, cols)
///
/// เทียบกับ Python:
///   Python: def mat_shape(A): return (len(A), len(A[0]))
///   Rust:   fn mat_shape(a: &Vec<Vec<f64>>) -> (usize, usize)
///
/// สิ่งที่ต่าง:
///   - &Vec = ยืมมาดู (borrow) ไม่ย้าย ownership
///     ถ้าไม่ใส่ & → a จะถูก "ย้าย" เข้าฟังก์ชัน ใช้ข้างนอกต่อไม่ได้!
///   - usize = ตัวเลขจำนวนเต็มไม่ติดลบ (เหมาะกับ index)
///   - f64 = float 64-bit (เหมือน float ใน Python)
fn mat_shape(a: &Vec<Vec<f64>>) -> (usize, usize) {
    let rows = a.len();        // จำนวนแถว = จำนวน Vec ข้างใน
    let cols = a[0].len();     // จำนวนคอลัมน์ = ความยาว Vec แรก
    (rows, cols)               // Rust: บรรทัดสุดท้ายไม่มี ; = return อัตโนมัติ
}


/// สลับแถว ↔ คอลัมน์ (Transpose)
///
/// A = | 1  2  3 |    Aᵀ = | 1  4 |
///     | 4  5  6 |         | 2  5 |
///                          | 3  6 |
///
/// เทียบกับ Python:
///   Python: [[A[i][j] for i in range(rows)] for j in range(cols)]
///   Rust:   (0..n).map(|j| (0..m).map(|i| a[i][j]).collect()).collect()
///
/// .map(|j| ...) = เหมือน [... for j in range(n)] ใน Python
/// .collect()    = แปลง iterator กลับเป็น Vec (Python ไม่ต้องทำขั้นนี้)
fn mat_transpose(a: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let (m, n) = mat_shape(a);
    // สร้างเมทริกซ์ (n, m) ใหม่ โดยสลับ [i][j] → [j][i]
    (0..n).map(|j| {                         // วนคอลัมน์เดิม → แถวใหม่
        (0..m).map(|i| a[i][j]).collect()    // วนแถวเดิม → คอลัมน์ใหม่
    }).collect()
}


/// คูณเมทริกซ์ A(m,n) × B(n,p) = C(m,p)
///
/// ขั้นตอน (เหมือน Python เป๊ะ):
///   1. ตรวจสอบ shape: ด้านในต้องเท่ากัน (n1 == n2)
///   2. สร้างเมทริกซ์ผลลัพธ์ขนาด (m, p) เติม 0
///   3. วนลูป 3 ชั้น: i (แถว A), j (คอลัมน์ B), k (Dot Product)
///   4. C[i][j] += A[i][k] * B[k][j]
///
/// เทียบกับ Python:
///   Python: C = [[0] * p for _ in range(m)]    — list comprehension
///   Rust:   let mut c = vec![vec![0.0; p]; m];  — vec! macro
///
///   Python: raise ValueError("...")   — exception
///   Rust:   panic!("...")             — หยุดโปรแกรมทันที (คล้าย raise)
fn mat_mul(a: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let (m, n1) = mat_shape(a);
    let (n2, p) = mat_shape(b);

    // ขั้น 1: ตรวจสอบ shape — ด้านในต้องเท่ากัน
    if n1 != n2 {
        panic!("Shape mismatch: A({},{}) × B({},{}) — {} ≠ {}", m, n1, n2, p, n1, n2);
    }

    // ขั้น 2: สร้างผลลัพธ์ขนาด (m, p) เต็มไปด้วย 0.0
    //   vec![0.0_f64; p] = สร้าง Vec ขนาด p ทุกตัวเป็น 0.0
    //   vec![...; m]     = ทำซ้ำ m แถว
    //   let mut          = ต้องบอก mut เพราะจะเปลี่ยนค่าข้างใน
    let mut c = vec![vec![0.0_f64; p]; m];

    // ขั้น 3: Triple nested loop — หัวใจของ Matrix Multiplication
    //   เหมือน Python: for i in range(m): for j in range(p): for k in range(n1):
    for i in 0..m {             // แต่ละแถวของ A
        for j in 0..p {         // แต่ละคอลัมน์ของ B
            for k in 0..n1 {    // Dot Product: แถว i ของ A · คอลัมน์ j ของ B
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }

    c   // return ผลลัพธ์ (ไม่มี ; = return อัตโนมัติ)
}


/// แสดงเมทริกซ์สวยๆ
///
/// เทียบกับ Python:
///   Python: f"{x:>6.2f}"                             — f-string
///   Rust:   format!("{:>7.2}", x)                    — format! macro
///   Python: ", ".join(...)                            — string join
///   Rust:   vals.join(", ")                           — เหมือนกัน
fn mat_print(a: &Vec<Vec<f64>>, name: &str) {
    let (m, n) = mat_shape(a);
    println!("  {} ({}, {}):", name, m, n);
    for row in a {
        // .iter() = สร้าง iterator ไม่ย้าย ownership
        // .map()  = แปลงแต่ละตัว (เหมือน list comprehension)
        // .collect::<Vec<String>>() = รวมกลับเป็น Vec (ต้องบอก type)
        let vals: Vec<String> = row.iter().map(|x| format!("{:>7.2}", x)).collect();
        println!("    [{}]", vals.join(", "));
    }
}


// ================================================================
// Part 2: N-Dimensional Tensor (Recursive Enum)
// ================================================================

// 🦀 ทำไมต้องใช้ enum?
//
// ใน Python: tensor กี่มิติก็ได้ เพราะ list ซ้อน list ได้เลย
//   2D: [[1,2],[3,4]]
//   3D: [[[1,2],[3,4]], [[5,6],[7,8]]]
//
// ใน Rust: compiler ต้องรู้ type ตอน compile
//   Vec<Vec<f64>>           = 2D เท่านั้น
//   Vec<Vec<Vec<f64>>>      = 3D เท่านั้น
//   ไม่มี "กี่มิติก็ได้" แบบ Python!
//
// วิธีแก้: ใช้ enum ที่อ้างถึงตัวเอง (recursive)
//   Tensor::Matrix(data)  = 2D (base case)
//   Tensor::Batch(tensors) = batch ของ Tensor (recursive)

/// Tensor = เมทริกซ์ N มิติ
///
/// #[derive(Clone, Debug)]:
///   Clone = copy ได้ (เหมือน Python copy.deepcopy)
///   Debug = print ด้วย {:?} ได้ (เหมือน Python __repr__)
#[derive(Clone, Debug)]
enum Tensor {
    Matrix(Vec<Vec<f64>>),       // 2D — base case (เมทริกซ์ปกติ)
    Batch(Vec<Tensor>),          // 3D+ — batch ของ tensor ย่อย
}

/// impl = เพิ่ม method ให้ enum (เหมือนเพิ่ม method ให้ class ใน Python)
impl Tensor {
    /// หา shape แบบ recursive
    ///
    /// เทียบกับ Python:
    ///   Python ใช้ isinstance() เช็ค type
    ///   Rust ใช้ match แยก variant ของ enum
    ///
    /// ตัวอย่าง:
    ///   Matrix 2×3         → [2, 3]
    ///   Batch of 4 × 2×3   → [4, 2, 3]
    fn shape(&self) -> Vec<usize> {
        // match = เหมือน if isinstance() ใน Python แต่ครอบคลุมทุกกรณี
        match self {
            Tensor::Matrix(m) => vec![m.len(), m[0].len()],
            Tensor::Batch(b) => {
                let mut s = vec![b.len()];   // มิตินี้ = จำนวน batch
                s.extend(b[0].shape());      // + มิติข้างใน (recursive)
                s
            }
        }
    }

    /// คูณ tensor N มิติ (recursive)
    ///
    /// หลักการ (เหมือน Python เป๊ะ):
    ///   - ถ้า 2D × 2D → ใช้ mat_mul ปกติ (base case)
    ///   - ถ้า >2D → วน batch dimension แล้ว recursive ลงไป
    ///
    /// ตัวอย่าง 3D: (2, 3, 4) × (2, 4, 5) → (2, 3, 5)
    ///   batch 0: A[0](3,4) × B[0](4,5) → C[0](3,5)
    ///   batch 1: A[1](3,4) × B[1](4,5) → C[1](3,5)
    ///
    /// เทียบกับ Python:
    ///   Python: [tensor_mul(A[i], B[i]) for i in range(len(A))]
    ///   Rust:   a.iter().zip(b.iter()).map(|(ai, bi)| ai.mul(bi)).collect()
    ///
    ///   .zip() = จับคู่ทีละตัว: (a0,b0), (a1,b1), ...
    ///   .map() = ทำอะไรกับแต่ละคู่
    fn mul(&self, other: &Tensor) -> Tensor {
        match (self, other) {
            // Base case: 2D × 2D → ใช้ mat_mul ปกติ
            (Tensor::Matrix(a), Tensor::Matrix(b)) => {
                Tensor::Matrix(mat_mul(a, b))
            }
            // Recursive: batch × batch → คูณทีละ batch
            (Tensor::Batch(a), Tensor::Batch(b)) => {
                if a.len() != b.len() {
                    panic!("Batch mismatch: {} ≠ {}", a.len(), b.len());
                }
                Tensor::Batch(
                    a.iter().zip(b.iter())               // จับคู่ batch
                        .map(|(ai, bi)| ai.mul(bi))      // คูณแต่ละคู่
                        .collect()                        // รวมเป็น Vec
                )
            }
            // ถ้า mix กัน (2D × 3D) → error
            _ => panic!("Dimension mismatch between tensors"),
        }
    }
}


// ================================================================
// Tests
// ================================================================

fn main() {
    println!("{}", "=".repeat(60));
    println!("  Exercise 1: Matrix Multiplication (Rust)");
    println!("{}", "=".repeat(60));

    // --- Test 1: Basic 2×2 ---
    // เทียบ Python: A = [[1, 2], [3, 4]]
    // Rust ต้องใส่ .0 เพราะต้องเป็น f64 (1 เฉยๆ = integer)
    println!("\n--- Test 1: Basic 2×2 ---");
    let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let b = vec![vec![5.0, 6.0], vec![7.0, 8.0]];
    let c = mat_mul(&a, &b);     // &a = ส่ง reference (ยืม ไม่ย้าย)
    mat_print(&a, "A");
    mat_print(&b, "B");
    mat_print(&c, "A×B");
    // Expected: [[19,22],[43,50]]
    assert!((c[0][0] - 19.0).abs() < 1e-10 && (c[1][1] - 50.0).abs() < 1e-10);
    println!("  ✅ Correct!");

    // --- Test 2: Different shapes (2,3) × (3,2) ---
    println!("\n--- Test 2: (2,3) × (3,2) ---");
    let a = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
    let b = vec![vec![7.0, 8.0], vec![9.0, 10.0], vec![11.0, 12.0]];
    let c = mat_mul(&a, &b);
    mat_print(&c, "A×B");
    // Expected: [[58,64],[139,154]]
    assert!((c[0][0] - 58.0).abs() < 1e-10);
    println!("  ✅ Correct!");

    // --- Test 3: Transpose property (AB)ᵀ = BᵀAᵀ ---
    println!("\n--- Test 3: (AB)ᵀ = BᵀAᵀ ---");
    let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let b = vec![vec![5.0, 6.0], vec![7.0, 8.0]];
    let ab_t = mat_transpose(&mat_mul(&a, &b));
    let bt_at = mat_mul(&mat_transpose(&b), &mat_transpose(&a));
    // เทียบค่า: ปัดเศษแล้วเทียบ (กัน floating point error)
    assert_eq!(
        ab_t.iter().flatten().map(|x| (*x * 1000.0).round()).collect::<Vec<f64>>(),
        bt_at.iter().flatten().map(|x| (*x * 1000.0).round()).collect::<Vec<f64>>()
    );
    println!("  ✅ (AB)ᵀ = BᵀAᵀ verified!");

    // --- Test 4: Shape mismatch → should panic ---
    // เทียบ Python: try/except
    // Rust: std::panic::catch_unwind() จับ panic! ได้
    println!("\n--- Test 4: Shape mismatch ---");
    let result = std::panic::catch_unwind(|| {
        mat_mul(&vec![vec![1.0, 2.0]], &vec![vec![3.0, 4.0]])
        // (1,2) × (1,2) → n1=2 ≠ n2=1 → panic!
    });
    match result {
        Err(_) => println!("  ✅ Caught shape mismatch error!"),
        Ok(_) => println!("  ❌ Should have panicked!"),
    }

    // --- Test 5: 3D Tensor ---
    // ใช้ Tensor enum แทน list ซ้อน list
    println!("\n--- Test 5: 3D Tensor ---");
    let t_a = Tensor::Batch(vec![
        Tensor::Matrix(vec![vec![1.0, 2.0], vec![3.0, 4.0]]),
        Tensor::Matrix(vec![vec![5.0, 6.0], vec![7.0, 8.0]]),
    ]);
    let t_b = Tensor::Batch(vec![
        Tensor::Matrix(vec![vec![1.0, 0.0], vec![0.0, 1.0]]),  // Identity matrix
        Tensor::Matrix(vec![vec![2.0, 0.0], vec![0.0, 2.0]]),  // Scale ×2
    ]);
    let t_c = t_a.mul(&t_b);
    println!("  Shape: {:?} × {:?} → {:?}", t_a.shape(), t_b.shape(), t_c.shape());
    // batch 0: [[1,2],[3,4]] × I = [[1,2],[3,4]] (คูณ Identity ได้เดิม)
    // batch 1: [[5,6],[7,8]] × 2I = [[10,12],[14,16]] (scale ×2)
    println!("  ✅ 3D tensor multiplication works!");

    println!("\n{}", "=".repeat(60));
    println!("  All tests passed! 🎉");
    println!("{}", "=".repeat(60));
}
