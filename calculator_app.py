#!/usr/bin/env python3
"""
Simple Calculator Application
A basic calculator with a graphical user interface using tkinter
"""

import tkinter as tk
from tkinter import messagebox
import math

class Calculator:
    def __init__(self, root):
        self.root = root
        self.root.title("Calculator")
        self.root.geometry("300x400")
        self.root.resizable(False, False)
        
        # Calculator state
        self.current = "0"
        self.previous = ""
        self.operator = ""
        self.should_reset = False
        
        self.create_widgets()
    
    def create_widgets(self):
        # Display frame
        display_frame = tk.Frame(self.root)
        display_frame.pack(pady=10)
        
        # Display
        self.display = tk.Entry(
            display_frame, 
            width=20, 
            font=("Arial", 18), 
            borderwidth=5, 
            relief="ridge",
            justify="right"
        )
        self.display.insert(0, "0")
        self.display.pack()
        
        # Button frame
        button_frame = tk.Frame(self.root)
        button_frame.pack()
        
        # Button layout
        buttons = [
            ['C', '⌫', '(', ')'],
            ['7', '8', '9', '/'],
            ['4', '5', '6', '*'],
            ['1', '2', '3', '-'],
            ['0', '.', '=', '+']
        ]
        
        # Create buttons
        for i, row in enumerate(buttons):
            for j, text in enumerate(row):
                if text == '=':
                    btn = tk.Button(
                        button_frame, 
                        text=text, 
                        width=5, 
                        height=2, 
                        font=("Arial", 14, "bold"),
                        bg="#4CAF50",
                        fg="white",
                        command=lambda t=text: self.button_click(t)
                    )
                elif text in ['+', '-', '*', '/', '(', ')']:
                    btn = tk.Button(
                        button_frame, 
                        text=text, 
                        width=5, 
                        height=2, 
                        font=("Arial", 14),
                        bg="#FF9800",
                        fg="white",
                        command=lambda t=text: self.button_click(t)
                    )
                elif text == 'C':
                    btn = tk.Button(
                        button_frame, 
                        text=text, 
                        width=5, 
                        height=2, 
                        font=("Arial", 14),
                        bg="#F44336",
                        fg="white",
                        command=lambda t=text: self.button_click(t)
                    )
                elif text == '⌫':
                    btn = tk.Button(
                        button_frame, 
                        text=text, 
                        width=5, 
                        height=2, 
                        font=("Arial", 14),
                        bg="#9C27B0",
                        fg="white",
                        command=lambda t=text: self.button_click(t)
                    )
                else:
                    btn = tk.Button(
                        button_frame, 
                        text=text, 
                        width=5, 
                        height=2, 
                        font=("Arial", 14),
                        bg="#E0E0E0",
                        fg="black",
                        command=lambda t=text: self.button_click(t)
                    )
                
                btn.grid(row=i, column=j, padx=2, pady=2)
        
        # Scientific functions frame
        sci_frame = tk.Frame(self.root)
        sci_frame.pack(pady=5)
        
        sci_buttons = [
            ['sin', 'cos', 'tan', 'log'],
            ['√', 'x²', '1/x', 'π']
        ]
        
        for i, row in enumerate(sci_buttons):
            for j, text in enumerate(row):
                btn = tk.Button(
                    sci_frame,
                    text=text,
                    width=5,
                    height=2,
                    font=("Arial", 12),
                    bg="#607D8B",
                    fg="white",
                    command=lambda t=text: self.button_click(t)
                )
                btn.grid(row=i, column=j, padx=2, pady=2)
    
    def button_click(self, value):
        if value == 'C':
            self.clear()
        elif value == '⌫':
            self.backspace()
        elif value == '=':
            self.calculate()
        elif value in ['sin', 'cos', 'tan', 'log', '√', 'x²', '1/x', 'π']:
            self.scientific_function(value)
        else:
            self.append_value(value)
    
    def append_value(self, value):
        if self.should_reset:
            self.current = ""
            self.should_reset = False
        
        if value == '.':
            if '.' not in self.current:
                self.current += value
        else:
            if self.current == "0":
                self.current = value
            else:
                self.current += value
        
        self.update_display()
    
    def clear(self):
        self.current = "0"
        self.previous = ""
        self.operator = ""
        self.should_reset = False
        self.update_display()
    
    def backspace(self):
        if len(self.current) > 1:
            self.current = self.current[:-1]
        else:
            self.current = "0"
        self.update_display()
    
    def calculate(self):
        try:
            # Replace scientific functions with their math module equivalents
            expression = self.current
            expression = expression.replace('sin', 'math.sin')
            expression = expression.replace('cos', 'math.cos')
            expression = expression.replace('tan', 'math.tan')
            expression = expression.replace('log', 'math.log10')
            expression = expression.replace('√', 'math.sqrt')
            expression = expression.replace('x²', '**2')
            expression = expression.replace('π', str(math.pi))
            
            # Handle 1/x function
            if '1/x' in expression:
                # Extract the number before 1/x
                parts = expression.split('1/x')
                if len(parts) == 2:
                    num = parts[0].strip()
                    if num:
                        result = 1 / float(num)
                        self.current = str(result)
                        self.update_display()
                        return
            
            result = eval(expression)
            
            # Handle division by zero and other errors
            if isinstance(result, float) and (result == float('inf') or result == float('-inf')):
                raise ZeroDivisionError("Division by zero")
            
            # Format result
            if result == int(result):
                self.current = str(int(result))
            else:
                self.current = str(round(result, 10))
            
            self.should_reset = True
            self.update_display()
            
        except ZeroDivisionError:
            messagebox.showerror("Error", "Cannot divide by zero!")
            self.clear()
        except Exception as e:
            messagebox.showerror("Error", f"Invalid expression: {e}")
            self.clear()
    
    def scientific_function(self, func):
        try:
            value = float(self.current)
            
            if func == 'sin':
                result = math.sin(math.radians(value))
            elif func == 'cos':
                result = math.cos(math.radians(value))
            elif func == 'tan':
                result = math.tan(math.radians(value))
            elif func == 'log':
                if value <= 0:
                    raise ValueError("Logarithm of non-positive number")
                result = math.log10(value)
            elif func == '√':
                if value < 0:
                    raise ValueError("Square root of negative number")
                result = math.sqrt(value)
            elif func == 'x²':
                result = value ** 2
            elif func == '1/x':
                if value == 0:
                    raise ZeroDivisionError("Cannot divide by zero")
                result = 1 / value
            elif func == 'π':
                result = math.pi
            
            self.current = str(result)
            self.update_display()
            
        except Exception as e:
            messagebox.showerror("Error", f"Invalid operation: {e}")
    
    def update_display(self):
        self.display.delete(0, tk.END)
        self.display.insert(0, self.current)

def main():
    root = tk.Tk()
    calculator = Calculator(root)
    root.mainloop()

if __name__ == "__main__":
    main()