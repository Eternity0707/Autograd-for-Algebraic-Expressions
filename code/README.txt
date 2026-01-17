Automatic Differentiation Calculator

📌 Overview

This program implements an Automatic Differentiation Calculator, which computes derivatives of mathematical expressions with respect to given variables. It supports:👉 Basic arithmetic operations: +, -, *, /, ^ (exponentiation)👉 Multi-variable differentiation👉 Expression simplification

⚙️ Environment Setup

Required Software

To compile and run this program, you need:

Operating System: Linux, macOS, or Windows (with MinGW)

Compiler: GCC (recommended) or any C compiler

Build Tools: make (optional, for automation)

Installation Instructions

For Linux/macOS

Ensure gcc is installed:

sudo apt update && sudo apt install gcc  # Ubuntu/Debian  
brew install gcc  # macOS (using Homebrew)  

For Windows

Install MinGW (Minimalist GNU for Windows).

Add MinGW’s bin directory to your system’s PATH.

Verify installation:

gcc --version  

🚀 Compilation & Execution

Compile the Program

Run the following command in the terminal:

gcc -o autodiff p2.c -lm  

(-lm links the math library required for some calculations.)

Run the Program

After compiling, execute the program:

./autodiff  

🛠 Usage Instructions

1️⃣ Start the Program

When you run the program, you will see a menu:

*****************************************
*         Automatic Differentiation     *
*****************************************
Supported operators: +, -, *, /, ^ (exponentiation)
Supports multi-variable expressions
Examples: x^2 + 2*y, (x+y)/(x-y), x^y

Please select an operation:
1. Input expression and calculate derivatives for all variables
2. Input expression and specify a variable for differentiation
3. Run predefined test cases
4. Exit program
Enter option (1/2/3/4):

2️⃣ Choose an Option

Option 1: Enter an expression, and the program will find all variables and compute their derivatives.

Option 2: Enter an expression and specify a variable for differentiation.

Option 3: Runs predefined test cases to demonstrate functionality.

Option 4: Exits the program.

3️⃣ Example Usage

Example 1: Differentiate x^2 + 2*x with respect to x

Enter a mathematical expression: x^2 + 2*x  
Found 1 variable: x  
Postfix expression: x 2 ^ 2 x * +  
Derivative with respect to x: (2 * x + 2)  

Example 2: Differentiate (x+y)/(x-y) with respect to x

Enter a mathematical expression: (x+y)/(x-y)  
Found 2 variables: x y  
Postfix expression: x y + x y - /  
Derivative with respect to x: ((1 * (x - y) - (x + y) * 1) / (x - y) ^ 2)  

🔍 Features & Limitations

✅ Features

✔ Supports multi-variable differentiation✔ Implements basic algebraic simplifications✔ Uses postfix notation for efficient computation

⚠ Limitations

⚠ Does not support advanced mathematical functions like sin(x), ln(x)⚠ The output derivative may not always be in its simplest form

🚀 Future Improvements

🔹 Extend functionality to support trigonometric and logarithmic functions🔹 Implement more advanced algebraic simplification🔹 Optimize computation for large expressions

📚 License

This project is open-source under the MIT License. Feel free to modify and improve it!

