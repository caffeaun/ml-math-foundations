# ML Math Foundations

พื้นฐานคณิตศาสตร์สำหรับ AI/ML Engineering — สรุปจากการเรียนรู้จริง พร้อมแบบฝึกหัด Python & Rust

---

## สารบัญ

### ทฤษฎี

| # | หัวข้อ | ไฟล์ | เนื้อหาหลัก |
|---|--------|------|-------------|
| 1 | [Linear Algebra](linear_algebra.md) | `linear_algebra.md` | Vector, Matrix, Dot/Cross Product, Eigenvalue, SVD, Norm, Broadcasting |
| 2 | [Calculus](calculus.md) | `calculus.md` | Derivative, Partial Derivative, Gradient, Chain Rule, Gradient Descent |
| 3 | [Probability](probability.md) | `probability.md` | Probability, Bayes, Distribution, Softmax, Cross-Entropy |

### แบบฝึกหัด

| # | หัวข้อ | Python | Rust | ใช้ความรู้จาก |
|---|--------|--------|------|--------------|
| 1 | Matrix Multiplication | [ex1_matmul_python.py](ex1_matmul_python.py) | [ex1_matmul_rust.rs](ex1_matmul_rust.rs) | Linear Algebra |
| 2 | Gradient Descent | [ex2_gradient_descent_python.py](ex2_gradient_descent_python.py) | [ex2_gradient_descent_rust.rs](ex2_gradient_descent_rust.rs) | Calculus |
| 3 | Softmax + Cross-Entropy | [ex3_softmax_crossentropy_python.py](ex3_softmax_crossentropy_python.py) | [ex3_softmax_crossentropy_rust.rs](ex3_softmax_crossentropy_rust.rs) | Probability |
| 4 | Neural Network (Backprop) | [ex4_neural_net_python.py](ex4_neural_net_python.py) | [ex4_neural_net_rust.rs](ex4_neural_net_rust.rs) | ทุกหัวข้อรวมกัน |

### Quick Start ภาษา

สำหรับคนที่มาจากภาษาอื่น อยากเขียน Python/Rust ให้ได้เร็ว:

| ไฟล์ | เนื้อหา |
|------|---------|
| [Python Quick Start](python_quickstart.md) | ตัวแปร, Data Structures, Control Flow, Functions, Classes, Built-ins |
| [Rust Quick Start](rust_quickstart.md) | ตัวแปร, Ownership/Borrowing, Structs, Error Handling, Iterator Chains |

---

## ภาพรวมความสัมพันธ์

```
Linear Algebra          Calculus              Probability
"ภาษาของ AI"           "วิธีเรียนรู้"           "วิธีตัดสินใจ"
Vector, Matrix          Derivative             Softmax
Dot Product    ───→    Gradient Descent  ───→  Cross-Entropy Loss
Tensor Mul              Chain Rule             Bayes' Theorem
      │                      │                      │
      └──────────────────────┴──────────────────────┘
                             │
                    Exercise 4: Neural Network
                    (รวมทุกอย่างเข้าด้วยกัน)
```

---

## ลำดับการเรียนแนะนำ

```
1. อ่านทฤษฎี Linear Algebra    →  ทำ Exercise 1 (Matrix Mul)
2. อ่านทฤษฎี Calculus           →  ทำ Exercise 2 (Gradient Descent)
3. อ่านทฤษฎี Probability        →  ทำ Exercise 3 (Softmax + CE)
4. ทำ Exercise 4 (Neural Net)   →  รวมทุกอย่างเข้าด้วยกัน
```

> แนะนำให้ทำ Python ก่อนเสมอ เพื่อเข้าใจ math → แล้วค่อยดู Rust เพื่อเทียบ syntax

---

## วิธีรันแบบฝึกหัด

### Python

ต้องมี Python 3 และ NumPy (เฉพาะ Exercise 1 ที่ใช้ NumPy สำหรับ verify ผลลัพธ์)

```bash
pip install numpy

python ex1_matmul_python.py
python ex2_gradient_descent_python.py
python ex3_softmax_crossentropy_python.py
python ex4_neural_net_python.py
```

### Rust

#### 1. ติดตั้ง Rust

```bash
# ติดตั้งผ่าน rustup (วิธีแนะนำอย่างเป็นทางการ)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

ระหว่างติดตั้งจะถามให้เลือก — กด `1` (default) ได้เลย

จากนั้น reload shell:

```bash
source "$HOME/.cargo/env"
```

ตรวจสอบว่าติดตั้งสำเร็จ:

```bash
rustc --version    # เช่น rustc 1.84.0
cargo --version    # เช่น cargo 1.84.0
```

#### 2. รันแบบฝึกหัด

`Cargo.toml` อยู่ที่ root แล้ว ใช้ `cargo run` ได้เลย ไม่ต้อง setup อะไรเพิ่ม:

```bash
cargo run --bin ex1_matmul
cargo run --bin ex2_gradient_descent
cargo run --bin ex3_softmax_crossentropy
cargo run --bin ex4_neural_net
```

> ครั้งแรกที่รัน `cargo run` จะ compile นานหน่อย ครั้งถัดไปจะเร็วมากเพราะ Rust cache ผลลัพธ์ไว้

**วิธีอื่น: ใช้ `rustc` โดยตรง (ไม่ต้องใช้ cargo)**

```bash
rustc ex1_matmul_rust.rs -o ex1_matmul && ./ex1_matmul
```

---

## โครงสร้างโปรเจค

```
ml-math-foundations/
├── README.md                              ← ไฟล์นี้
├── Cargo.toml                             ← Rust project config
├── .gitignore
│
├── linear_algebra.md                      ← ทฤษฎี 1: Linear Algebra
├── calculus.md                            ← ทฤษฎี 2: Calculus
├── probability.md                         ← ทฤษฎี 3: Probability
│
├── ex1_matmul_python.py                   ← แบบฝึกหัด 1 (Python)
├── ex1_matmul_rust.rs                     ← แบบฝึกหัด 1 (Rust)
├── ex2_gradient_descent_python.py         ← แบบฝึกหัด 2 (Python)
├── ex2_gradient_descent_rust.rs           ← แบบฝึกหัด 2 (Rust)
├── ex3_softmax_crossentropy_python.py     ← แบบฝึกหัด 3 (Python)
├── ex3_softmax_crossentropy_rust.rs       ← แบบฝึกหัด 3 (Rust)
├── ex4_neural_net_python.py               ← แบบฝึกหัด 4 (Python)
├── ex4_neural_net_rust.rs                 ← แบบฝึกหัด 4 (Rust)
│
├── python_quickstart.md                   ← Quick Start: Python
└── rust_quickstart.md                     ← Quick Start: Rust
```
