# Python Quick Start สำหรับโปรแกรมเมอร์

> รู้ภาษาอื่นอยู่แล้ว อยากเขียน Python ให้ได้เร็ว — ดูไฟล์นี้ไฟล์เดียวพอ

---

## ตัวแปรและ Type

```python
# ไม่ต้องประกาศ type — Python เดาให้
x = 10              # int
y = 3.14            # float
name = "hello"      # str
flag = True         # bool (ตัว T ใหญ่!)

# เปลี่ยน type ได้ตลอด (dynamic typing)
x = "now I'm a string"

# Type hint (optional — ไม่บังคับ แค่ช่วยอ่าน)
age: int = 25
pi: float = 3.14
```

### เทียบกับภาษาอื่น

| ภาษาอื่น | Python |
|-----------|--------|
| `int x = 10;` (Java/C) | `x = 10` |
| `let x: i32 = 10;` (Rust) | `x = 10` |
| `var x = 10` (JS/Go) | `x = 10` |
| `const PI = 3.14` (JS) | `PI = 3.14` (ไม่มี const จริงๆ ใช้ UPPER_CASE เป็นสัญญา) |

---

## Data Structures

### List (= Array/Vector ในภาษาอื่น)

```python
nums = [1, 2, 3, 4, 5]       # สร้าง list
nums[0]                        # 1 (index เริ่มจาก 0)
nums[-1]                       # 5 (ตัวสุดท้าย!)
nums[1:3]                      # [2, 3] (slice: index 1 ถึง 2)
len(nums)                      # 5

# แก้ไข
nums.append(6)                 # เพิ่มท้าย → [1,2,3,4,5,6]
nums.insert(0, 0)              # แทรกที่ index 0
nums.pop()                     # ดึงตัวสุดท้ายออก
nums.remove(3)                 # ลบตัวที่มีค่า 3

# List comprehension (จุดเด่นของ Python!)
squares = [x**2 for x in range(5)]           # [0, 1, 4, 9, 16]
evens = [x for x in range(10) if x % 2 == 0] # [0, 2, 4, 6, 8]

# Nested (2D matrix)
matrix = [[1, 2, 3],
          [4, 5, 6]]
matrix[0][1]                   # 2 (แถว 0, คอลัมน์ 1)
```

### Tuple (= ค่าคงที่ แก้ไขไม่ได้)

```python
point = (3, 4)                 # สร้าง tuple
x, y = point                   # unpack: x=3, y=4
point[0]                       # 3
# point[0] = 5                 # Error! tuple แก้ไขไม่ได้
```

### Dict (= HashMap/Object ในภาษาอื่น)

```python
person = {"name": "John", "age": 30}
person["name"]                 # "John"
person["email"] = "j@mail.com" # เพิ่ม key
person.get("phone", "N/A")    # "N/A" (default ถ้าไม่มี key)

# Dict comprehension
squares = {x: x**2 for x in range(5)}  # {0:0, 1:1, 2:4, 3:9, 4:16}
```

### Set (= ไม่ซ้ำ ไม่เรียงลำดับ)

```python
s = {1, 2, 3, 2, 1}           # {1, 2, 3} (ซ้ำหายไป)
s.add(4)
s.remove(1)
```

### เทียบกับภาษาอื่น

| โครงสร้าง | Python | Rust | JS | Java |
|-----------|--------|------|----|------|
| Dynamic array | `list` | `Vec<T>` | `Array` | `ArrayList<T>` |
| Fixed values | `tuple` | `(T1, T2)` | — | — |
| Key-value | `dict` | `HashMap<K,V>` | `Object/Map` | `HashMap<K,V>` |
| Unique set | `set` | `HashSet<T>` | `Set` | `HashSet<T>` |

---

## Control Flow

```python
# if/elif/else (ใช้ indentation ไม่ใช่ {})
if x > 0:
    print("positive")
elif x == 0:
    print("zero")
else:
    print("negative")

# Ternary (one-liner)
result = "big" if x > 10 else "small"

# for loop
for i in range(5):             # 0, 1, 2, 3, 4
    print(i)

for item in [10, 20, 30]:     # วน list
    print(item)

for i, item in enumerate(["a", "b", "c"]):  # index + value
    print(i, item)             # 0 a, 1 b, 2 c

for a, b in zip([1,2,3], [4,5,6]):  # วนคู่กัน
    print(a, b)                # 1 4, 2 5, 3 6

# while
while x > 0:
    x -= 1
```

---

## Functions

```python
# ฟังก์ชันพื้นฐาน
def add(a, b):
    return a + b

# Default parameter
def greet(name, greeting="Hello"):
    return f"{greeting}, {name}!"

# Multiple return values (ใช้ tuple)
def min_max(nums):
    return min(nums), max(nums)

lo, hi = min_max([3, 1, 4, 1, 5])   # lo=1, hi=5

# Lambda (anonymous function)
square = lambda x: x**2
square(5)                      # 25

# ใช้กับ map/filter
list(map(lambda x: x**2, [1,2,3]))    # [1, 4, 9]
list(filter(lambda x: x > 2, [1,2,3])) # [3]
```

---

## Classes

```python
class Dog:
    def __init__(self, name, age):     # constructor
        self.name = name               # instance variable
        self.age = age

    def bark(self):                    # method (ต้องมี self)
        return f"{self.name} says Woof!"

    def __str__(self):                 # เหมือน toString()
        return f"Dog({self.name}, {self.age})"

dog = Dog("Buddy", 3)
print(dog.bark())              # "Buddy says Woof!"
print(dog)                     # "Dog(Buddy, 3)"
```

---

## Error Handling

```python
try:
    result = 10 / 0
except ZeroDivisionError as e:
    print(f"Error: {e}")
except Exception as e:         # จับทุก error
    print(f"Unknown: {e}")
finally:
    print("always runs")

# Raise error
def divide(a, b):
    if b == 0:
        raise ValueError("Cannot divide by zero!")
    return a / b
```

---

## Built-in Functions ที่ใช้บ่อย

```python
# Math
abs(-5)                        # 5
max(1, 3, 2)                  # 3
min(1, 3, 2)                  # 1
sum([1, 2, 3])                # 6
round(3.14159, 2)             # 3.14

# Type conversion
int("42")                      # 42
float("3.14")                  # 3.14
str(42)                        # "42"
list(range(5))                 # [0, 1, 2, 3, 4]

# String
"hello world".split()          # ["hello", "world"]
", ".join(["a", "b", "c"])    # "a, b, c"
f"x = {x}, y = {y}"           # f-string (format)

# Functional
list(map(fn, iterable))        # ใช้ fn กับทุกตัว
list(filter(fn, iterable))     # เก็บเฉพาะที่ fn return True
list(zip(a, b))                # จับคู่ [(a0,b0), (a1,b1), ...]
sorted([3,1,2])                # [1,2,3] (ไม่แก้ต้นฉบับ)
reversed([1,2,3])              # iterator [3,2,1]
```

---

## Import

```python
import math                    # import ทั้ง module
math.sqrt(16)                  # 4.0
math.pi                        # 3.14159...
math.exp(1)                    # 2.71828... (e^1)
math.log(10)                   # 2.302... (ln, ไม่ใช่ log10!)

from math import sqrt, pi     # import เฉพาะที่ใช้
sqrt(16)                       # ใช้ได้เลยไม่ต้อง math.

import random
random.random()                # 0.0-1.0
random.randint(1, 6)           # 1-6 (รวมทั้ง 2 ขอบ!)
random.gauss(0, 1)             # Normal distribution
random.seed(42)                # ตั้ง seed ให้ผลเหมือนเดิม
```

---

## สิ่งที่ต่างจากภาษาอื่นมากที่สุด

| เรื่อง | Python | ภาษาอื่น |
|--------|--------|----------|
| **Block** | Indentation (tab/space) | `{}` curly braces |
| **Semicolon** | ไม่ต้อง | ต้องใส่ `;` |
| **Type** | Dynamic (ไม่ต้องประกาศ) | Static (ต้องประกาศ) |
| **Index ติดลบ** | `a[-1]` = ตัวสุดท้าย | ไม่มี |
| **Slice** | `a[1:3]` | ต้องเขียนเอง |
| **Multiple return** | `return a, b` | ต้อง struct/tuple |
| **List comprehension** | `[x**2 for x in range(5)]` | ต้องเขียน loop |
| **self** | ต้องใส่เป็น parameter แรก | this/self อัตโนมัติ |
| **Boolean** | `True`/`False` (ตัวใหญ่) | `true`/`false` |
| **None** | `None` | `null`/`nil`/`None` |
| **and/or/not** | `and`, `or`, `not` | `&&`, `\|\|`, `!` |
