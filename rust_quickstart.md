# Rust Quick Start สำหรับโปรแกรมเมอร์

> รู้ภาษาอื่นอยู่แล้ว อยากเขียน Rust ให้ได้เร็ว — ดูไฟล์นี้ไฟล์เดียวพอ

---

## ตัวแปรและ Type

```rust
// ตัวแปร immutable (เปลี่ยนค่าไม่ได้!) — default ของ Rust
let x = 10;              // i32 (compiler เดา type ให้)
let y: f64 = 3.14;       // ระบุ type เอง
let name = "hello";      // &str (string reference)
let flag = true;         // bool

// x = 20;               // ❌ Error! ต้องใส่ mut

// ตัวแปร mutable (เปลี่ยนค่าได้ — ต้องบอก mut)
let mut count = 0;
count += 1;              // ✅ OK เพราะมี mut

// Constants (ต้องระบุ type เสมอ)
const MAX_SIZE: usize = 100;
```

### เทียบกับภาษาอื่น

| ภาษาอื่น | Rust |
|-----------|------|
| `int x = 10;` (Java/C) | `let x: i32 = 10;` |
| `x = 10` (Python) | `let x = 10;` |
| `let x = 10` (JS) | `let x = 10;` (immutable!) |
| `let mut x = 10` | `var x = 10` (JS), `x = 10` (Python) |

### Numeric Types

```rust
// Integer (ต่างจาก Python ที่มีแค่ int)
let a: i32 = 42;         // 32-bit signed (-2B to 2B)
let b: i64 = 42;         // 64-bit signed
let c: usize = 42;       // pointer-sized unsigned (ใช้เป็น index)

// Float
let d: f64 = 3.14;       // 64-bit float (default)
let e: f32 = 3.14;       // 32-bit float

// ⚠️ Rust ไม่แปลง type อัตโนมัติ!
let x: i32 = 5;
let y: f64 = x as f64;   // ต้อง cast เอง (Python ทำให้อัตโนมัติ)
```

---

## Data Structures

### Vec (= list/Array ในภาษาอื่น)

```rust
// สร้าง Vec
let nums = vec![1, 2, 3, 4, 5];       // vec! macro
let zeros = vec![0.0; 10];             // 10 ตัว เป็น 0.0 ทั้งหมด

// อ่านค่า
nums[0]                                // 1
nums.len()                             // 5
nums.last()                            // Some(5)

// แก้ไข (ต้อง mut!)
let mut nums = vec![1, 2, 3];
nums.push(4);                          // เพิ่มท้าย
nums.pop();                            // ดึงตัวสุดท้ายออก → Some(4)
nums.insert(0, 0);                     // แทรกที่ index 0
nums.remove(1);                        // ลบ index 1

// Iterator chains (แทน list comprehension ของ Python)
// Python: squares = [x**2 for x in range(5)]
let squares: Vec<i32> = (0..5).map(|x| x * x).collect();

// Python: evens = [x for x in range(10) if x % 2 == 0]
let evens: Vec<i32> = (0..10).filter(|x| x % 2 == 0).collect();

// 2D Matrix
let matrix = vec![vec![1, 2, 3],
                  vec![4, 5, 6]];
matrix[0][1]                           // 2
```

### Tuple

```rust
let point = (3, 4);                    // tuple
let (x, y) = point;                    // destructure
point.0                                // 3 (ใช้ .0 .1 .2 ...)

// ต่างจาก Python: tuple ของ Rust มี type ต่างกันได้
let mixed: (i32, f64, &str) = (1, 3.14, "hello");
```

### HashMap (= dict/Object ในภาษาอื่น)

```rust
use std::collections::HashMap;

let mut scores = HashMap::new();
scores.insert("Alice", 90);
scores.insert("Bob", 85);

scores.get("Alice")                    // Some(&90)
scores.get("Unknown")                  // None (ไม่ panic)

// ⚠️ Rust ไม่มี dict comprehension แบบ Python
```

### เทียบกับภาษาอื่น

| โครงสร้าง | Rust | Python | JS |
|-----------|------|--------|----|
| Dynamic array | `Vec<T>` | `list` | `Array` |
| Fixed values | `(T1, T2)` | `tuple` | — |
| Key-value | `HashMap<K,V>` | `dict` | `Map/Object` |
| Unique set | `HashSet<T>` | `set` | `Set` |
| Fixed-size array | `[T; N]` | — | — |

---

## Control Flow

```rust
// if/else (ไม่ต้อง () รอบ condition, ใช้ {} เสมอ)
if x > 0 {
    println!("positive");
} else if x == 0 {
    println!("zero");
} else {
    println!("negative");
}

// if เป็น expression ได้! (เหมือน ternary)
let result = if x > 10 { "big" } else { "small" };

// for loop
for i in 0..5 {                        // 0, 1, 2, 3, 4 (ไม่รวม 5)
    println!("{}", i);
}
for i in 0..=5 {                       // 0, 1, 2, 3, 4, 5 (รวม 5)
    println!("{}", i);
}

for item in &vec![10, 20, 30] {        // & = ยืม ไม่ย้าย ownership
    println!("{}", item);
}

for (i, item) in vec!["a", "b", "c"].iter().enumerate() {
    println!("{} {}", i, item);         // 0 a, 1 b, 2 c
}

for (a, b) in [1,2,3].iter().zip([4,5,6].iter()) {
    println!("{} {}", a, b);            // 1 4, 2 5, 3 6
}

// while
while x > 0 {
    x -= 1;
}

// loop (infinite — ใช้ break ออก)
loop {
    if done { break; }
}

// match (เหมือน switch แต่ทรงพลังกว่า)
match x {
    0 => println!("zero"),
    1..=9 => println!("single digit"),
    _ => println!("big"),              // _ = default
}
```

---

## Functions

```rust
// ฟังก์ชันพื้นฐาน (ต้องระบุ type ของ parameter และ return)
fn add(a: i32, b: i32) -> i32 {
    a + b                              // ไม่มี ; = return อัตโนมัติ
}
// ⚠️ a + b  (return)  vs  a + b;  (ไม่ return — ได้ ())

// ไม่มี return value
fn greet(name: &str) {
    println!("Hello, {}!", name);
}

// Multiple return values (ใช้ tuple)
fn min_max(nums: &Vec<i32>) -> (i32, i32) {
    let lo = *nums.iter().min().unwrap();
    let hi = *nums.iter().max().unwrap();
    (lo, hi)
}
let (lo, hi) = min_max(&vec![3, 1, 4, 1, 5]);

// Closure (= lambda ใน Python)
let square = |x: i32| x * x;
square(5)                              // 25

// ใช้กับ iterator
vec![1,2,3].iter().map(|x| x * x).collect::<Vec<i32>>()   // [1, 4, 9]
vec![1,2,3].iter().filter(|x| **x > 2).collect::<Vec<&i32>>() // [&3]
```

---

## Structs + impl (แทน Class)

```rust
// struct = เก็บข้อมูล (เหมือน class attributes)
struct Dog {
    name: String,
    age: u32,
}

// impl = เพิ่ม methods (เหมือน class methods)
impl Dog {
    // constructor (ไม่มี __init__ ใช้ fn new() แทน)
    fn new(name: &str, age: u32) -> Self {
        Dog {
            name: name.to_string(),
            age,                       // shorthand: age: age
        }
    }

    // method ที่อ่านอย่างเดียว (&self)
    fn bark(&self) -> String {
        format!("{} says Woof!", self.name)
    }

    // method ที่แก้ไข struct (&mut self)
    fn birthday(&mut self) {
        self.age += 1;
    }
}

let mut dog = Dog::new("Buddy", 3);
println!("{}", dog.bark());            // "Buddy says Woof!"
dog.birthday();                        // age = 4
```

### เทียบ Python class ↔ Rust struct

| Python | Rust |
|--------|------|
| `class Dog:` | `struct Dog {}` + `impl Dog {}` |
| `def __init__(self, name):` | `fn new(name: &str) -> Self` |
| `self.name = name` | `Dog { name: name.to_string() }` |
| `def bark(self):` | `fn bark(&self) ->` |
| `dog = Dog("Buddy")` | `Dog::new("Buddy")` |

---

## Ownership & Borrowing (สิ่งที่ Rust มีแต่ภาษาอื่นไม่มี)

```rust
// Ownership: ค่าแต่ละตัวมี "เจ้าของ" 1 คนเท่านั้น
let s1 = String::from("hello");
let s2 = s1;                           // s1 ถูก "ย้าย" ไป s2
// println!("{}", s1);                  // ❌ Error! s1 ถูกย้ายแล้ว

// Borrowing: "ยืม" มาดู ไม่ย้าย
let s1 = String::from("hello");
let s2 = &s1;                          // ยืมมาดู (immutable borrow)
println!("{} {}", s1, s2);             // ✅ ทั้งคู่ใช้ได้

// Mutable borrow: ยืมมาแก้
let mut s = String::from("hello");
let r = &mut s;                        // ยืมมาแก้ (มีได้แค่ 1 ตัว!)
r.push_str(" world");

// ⚠️ กฎสำคัญ:
//   - มี &mut ได้แค่ 1 ตัว ในเวลาเดียว
//   - มี & ได้หลายตัว แต่ห้ามมี &mut พร้อมกัน
//   - เจ้าของออกจาก scope → ค่าถูกทิ้ง (drop) อัตโนมัติ
```

### เทียบกับภาษาอื่น

| ภาษา | Memory Management |
|-------|-------------------|
| **Python/JS/Java** | Garbage Collector (อัตโนมัติ ไม่ต้องคิด) |
| **C/C++** | Manual (malloc/free — ลืมได้ = memory leak) |
| **Rust** | Ownership (compile-time check — ปลอดภัย ไม่ต้อง GC) |

---

## Error Handling

```rust
// Rust ไม่มี try/catch — ใช้ Result<T, E> แทน
// Ok(value) = สำเร็จ,  Err(error) = ล้มเหลว

fn divide(a: f64, b: f64) -> Result<f64, String> {
    if b == 0.0 {
        Err("Cannot divide by zero!".to_string())  // เหมือน raise
    } else {
        Ok(a / b)                                    // เหมือน return
    }
}

// จัดการ Result
match divide(10.0, 3.0) {
    Ok(result) => println!("Result: {}", result),
    Err(e) => println!("Error: {}", e),
}

// .unwrap() = ดึงค่าออก (panic ถ้า Err) — ใช้ตอน prototype
let result = divide(10.0, 3.0).unwrap();

// Option<T> = อาจมีหรือไม่มีค่า (แทน null/None)
// Some(value) = มี,  None = ไม่มี
let nums = vec![1, 2, 3];
nums.first()                           // Some(&1)
let empty: Vec<i32> = vec![];
empty.first()                          // None

// panic! = หยุดโปรแกรมทันที (เหมือน raise Exception ใน Python)
// ใช้เฉพาะกรณีที่ recover ไม่ได้
panic!("Something went terribly wrong!");
```

### เทียบ Python ↔ Rust

| Python | Rust |
|--------|------|
| `try: ... except: ...` | `match result { Ok(v) => ..., Err(e) => ... }` |
| `raise ValueError(...)` | `return Err(...)` หรือ `panic!(...)` |
| `None` | `Option::None` |
| `if x is not None:` | `if let Some(v) = x { ... }` |

---

## String (มี 2 แบบ!)

```rust
// &str = string reference (ยืมมาดู อ่านอย่างเดียว)
let s1: &str = "hello";               // string literal = &str เสมอ

// String = owned string (เป็นเจ้าของ แก้ไขได้)
let mut s2 = String::from("hello");
s2.push_str(" world");

// แปลงระหว่างกัน
let s3: String = "hello".to_string();  // &str → String
let s4: &str = &s3;                    // String → &str (ยืม)

// Format string (เหมือน f-string ใน Python)
// Python: f"x = {x}, y = {y}"
let msg = format!("x = {}, y = {}", x, y);
println!("x = {}, y = {:.2}", 3, 3.14159);   // x = 3, y = 3.14
```

---

## Common Functions

```rust
// Math
(5.0_f64).abs()                        // 5.0
(5.0_f64).sqrt()                       // 2.236...
(5.0_f64).powf(2.0)                    // 25.0
(5.0_f64).ln()                         // 1.609... (natural log)
f64::max(3.0, 5.0)                     // 5.0

// Constants
use std::f64::consts::{PI, E};
PI                                     // 3.14159...
E                                      // 2.71828...

// Vec operations
let v = vec![3, 1, 4, 1, 5];
v.len()                                // 5
v.iter().sum::<i32>()                  // 14
v.iter().min()                         // Some(&1)
v.iter().max()                         // Some(&5)
v.contains(&4)                         // true
v.iter().position(|&x| x == 4)        // Some(2)

// Sort (ต้อง mut)
let mut v = vec![3, 1, 4, 1, 5];
v.sort();                              // [1, 1, 3, 4, 5]

// String operations
"hello world".split_whitespace().collect::<Vec<&str>>()  // ["hello", "world"]
vec!["a", "b", "c"].join(", ")        // "a, b, c"
```

---

## Print (println! macro)

```rust
println!("Hello!");                    // ขึ้นบรรทัดใหม่
print!("No newline");                  // ไม่ขึ้นบรรทัดใหม่

// Format specifiers
println!("{}", 42);                    // 42
println!("{:.2}", 3.14159);            // 3.14 (ทศนิยม 2)
println!("{:>10}", "right");           // "     right" (จัดขวา ความกว้าง 10)
println!("{:?}", vec![1,2,3]);         // [1, 2, 3] (debug format)
println!("{:#?}", vec![1,2,3]);        // pretty debug
```

---

## Iterator Chains (สิ่งที่ใช้แทน List Comprehension)

```rust
// Python → Rust เทียบทีละตัว

// Python: [x * 2 for x in nums]
nums.iter().map(|x| x * 2).collect::<Vec<_>>()

// Python: [x for x in nums if x > 3]
nums.iter().filter(|x| **x > 3).collect::<Vec<_>>()

// Python: sum(nums)
nums.iter().sum::<i32>()

// Python: all(x > 0 for x in nums)
nums.iter().all(|x| *x > 0)

// Python: any(x > 10 for x in nums)
nums.iter().any(|x| *x > 10)

// Python: list(zip(a, b))
a.iter().zip(b.iter()).collect::<Vec<_>>()

// Python: enumerate(nums)
nums.iter().enumerate().collect::<Vec<_>>()

// Python: list(reversed(nums))
nums.iter().rev().collect::<Vec<_>>()

// Chain multiple operations
// Python: sum(x**2 for x in nums if x > 0)
nums.iter().filter(|x| **x > 0).map(|x| x * x).sum::<i32>()
```

---

## สิ่งที่ต่างจากภาษาอื่นมากที่สุด

| เรื่อง | Rust | ภาษาอื่น |
|--------|------|----------|
| **Immutable default** | `let x` ไม่เปลี่ยนค่าได้ | ส่วนใหญ่ mutable default |
| **Ownership** | ค่ามีเจ้าของ 1 คน ย้ายแล้วใช้ไม่ได้ | GC หรือ manual |
| **Borrowing** | `&` ยืมดู, `&mut` ยืมแก้ | ไม่มี concept นี้ |
| **No null** | ใช้ `Option<T>` แทน | `null`/`nil`/`None` |
| **No exceptions** | ใช้ `Result<T,E>` แทน | `try/catch` |
| **No garbage collector** | Ownership + Drop | GC (Python/JS/Java) |
| **Semicolons matter** | ไม่มี `;` = return | `;` แค่จบ statement |
| **String 2 แบบ** | `&str` (ยืม) vs `String` (เป็นเจ้าของ) | มีแบบเดียว |
| **No class** | `struct` + `impl` แยกกัน | `class` รวม |
| **Macro** | `println!()`, `vec![]` (มี `!`) | เป็นฟังก์ชันปกติ |
| **Type inference** | compiler เดาได้ แต่บางทีต้องบอก | Dynamic หรือต้องบอกเสมอ |
