# Gradient Descent to find minimum of a polynomial
# I started with a simple case and built up from there

# represent polynomial as list of coefficients


def evaluate(coeffs, x):
    result = 0
    for i, c in enumerate(coeffs):
        result += c * (x ** i)
    return result

def analytical_derivative(coeffs):
    deriv = []
    for i in range(1, len(coeffs)):
        deriv.append(i * coeffs[i])
    return deriv

def numerical_derivative(coeffs, x, h=1e-5):
    # instead of doing the math, just measure the slope numerically
    # central difference is more accurate than one-sided
    return (evaluate(coeffs, x + h) - evaluate(coeffs, x - h)) / (2 * h)

def gradient_descent(coeffs, start_x, learning_rate=0.01, max_steps=1000, use_numerical=False):
    x = start_x
    history = [x]

    for step in range(max_steps):
        if use_numerical:
            slope = numerical_derivative(coeffs, x)
        else:
            deriv_coeffs = analytical_derivative(coeffs)
            slope = evaluate(deriv_coeffs, x)

        # move opposite to slope (downhill)
        x_new = x - learning_rate * slope

        # stop if not moving much
        if abs(x_new - x) < 1e-6:
            break

        x = x_new
        history.append(x)

    return x, evaluate(coeffs, x), history

# try a few polynomials
# x^2 - 4x + 4 -> minimum at x=2
poly1 = [4, -4, 1]

# x^4 - 3x^3 + 2 (from the problem statement)
poly2 = [2, 0, 0, -3, 1]

print("=== Polynomial 1: x^2 - 4x + 4 ===")
x_min, f_min, hist = gradient_descent(poly1, start_x=0.0)
print(f"  Analytical derivative -> min at x={x_min:.4f}, f(x)={f_min:.4f}")
print(f"  Steps taken: {len(hist)}")

x_min2, f_min2, hist2 = gradient_descent(poly1, start_x=0.0, use_numerical=True)
print(f"  Numerical derivative  -> min at x={x_min2:.4f}, f(x)={f_min2:.4f}")

print("\n=== Polynomial 2: x^4 - 3x^3 + 2 ===")
# this one has local minima so I try a few starting points
best_x = None
best_f = float('inf')

for start in [-2, 0, 2, 4]:
    x_min, f_min, _ = gradient_descent(poly2, start_x=float(start), learning_rate=0.005)
    print(f"  start={start} -> x={x_min:.4f}, f(x)={f_min:.4f}")
    if f_min < best_f:
        best_f = f_min
        best_x = x_min

print(f"\n  Best minimum found: x={best_x:.4f}, f(x)={best_f:.4f}")
print("  (tried multiple starts because this polynomial has local minima)")

# plot the result
import matplotlib.pyplot as plt
import numpy as np

x_vals = np.linspace(-1, 4, 300)
y_vals = [evaluate(poly2, x) for x in x_vals]

plt.figure(figsize=(8, 5))
plt.plot(x_vals, y_vals, label="x^4 - 3x^3 + 2")
plt.axvline(best_x, color='red', linestyle='--', label=f"min at x={best_x:.2f}")
plt.scatter([best_x], [best_f], color='red', zorder=5)
plt.legend()
plt.title("Gradient Descent - finding minimum")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.ylim(-5, 10)
plt.savefig("gradient_descent_result.png", dpi=100)
plt.show()
print("\nPlot saved.")
