"""
Análisis integrado del sistema de Lorenz
=========================================
Combina:
  1. Exponente de Lyapunov (algoritmo de Benettin corregido)
  2. Atractor de Lorenz con dos trayectorias (A y B)
  3. Divergencia entre trayectorias
  4. Evolución temporal con horizonte de predictibilidad

"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import expm


# ─────────────────────────────────────────────
# 1. DEFINICIÓN DEL SISTEMA
# ─────────────────────────────────────────────

def lorenz(t, state, sigma, rho, beta):
    x, y, z = state
    return [
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z
    ]

def lorenz_jacobian(state, sigma, rho, beta):
    x, y, z = state
    return np.array([
        [-sigma,   sigma,    0    ],
        [rho - z,  -1,      -x   ],
        [y,         x,      -beta]
    ])


# ─────────────────────────────────────────────
# 2. PARÁMETROS — modifica aquí
# ─────────────────────────────────────────────

sigma = 10.0
rho   = 28.0
beta  = 8.0 / 3.0        # exacto
params = (sigma, rho, beta)

epsilon = 1e-6            # perturbación infinitesimal entre A y B

# Simulación del atractor
t_start, t_end = 0, 40
n_puntos       = 8000

# Cálculo del exponente de Lyapunov
dt_lyap    = 0.01         # paso de integración
pasos      = 12000        # total de iteraciones
transitorio = 1000        # pasos descartados antes de acumular λ


# ─────────────────────────────────────────────
# 3. INTEGRACIÓN DE LAS DOS TRAYECTORIAS (A y B)
# ─────────────────────────────────────────────

estado_A = [0.0, 1.0,       0.0]
estado_B = [0.0, 1.0 + epsilon, 0.0]
t_span   = (t_start, t_end)
t_eval   = np.linspace(t_start, t_end, n_puntos)

sol_A = solve_ivp(lorenz, t_span, estado_A, args=params,
                  method='RK45', t_eval=t_eval, rtol=1e-9, atol=1e-11)
sol_B = solve_ivp(lorenz, t_span, estado_B, args=params,
                  method='RK45', t_eval=t_eval, rtol=1e-9, atol=1e-11)

xA, yA, zA = sol_A.y
xB, yB, zB = sol_B.y
tiempo      = sol_A.t

# Distancia entre trayectorias a lo largo del tiempo
distancia = np.sqrt((xA - xB)**2 + (yA - yB)**2 + (zA - zB)**2)
log_distancia = np.log(np.maximum(distancia, 1e-15))


# ─────────────────────────────────────────────
# 4. CÁLCULO DEL EXPONENTE MÁXIMO DE LYAPUNOV
#    (algoritmo de Benettin con correcciones)
# ─────────────────────────────────────────────

estado = np.array(estado_A, dtype=float)

# Vector de perturbación aleatorio normalizado
rng = np.random.default_rng(42)
w   = rng.standard_normal(3)
w  /= np.linalg.norm(w)

suma_lyapunov = 0.0
historial_lle = []   # para graficar la convergencia

for i in range(pasos):
    # Avanzar la trayectoria con RK45
    sol = solve_ivp(lorenz, (0, dt_lyap), estado, args=params,
                    method='RK45', rtol=1e-9, atol=1e-11)
    estado_sig = sol.y[:, -1]

    # Jacobiano en el estado SIGUIENTE (corrección clave)
    J = lorenz_jacobian(estado_sig, sigma, rho, beta)

    # Evolución exacta del vector tangente: expm(J·dt)·w
    w_sig = expm(J * dt_lyap) @ w

    # Factor de expansión local
    norma = np.linalg.norm(w_sig)

    # Acumular solo después del transitorio
    if i >= transitorio:
        suma_lyapunov += np.log(norma)
        pasos_efectivos = i - transitorio + 1
        lle_actual      = suma_lyapunov / (pasos_efectivos * dt_lyap)
        historial_lle.append(lle_actual)

    # Renormalizar
    w      = w_sig / norma
    estado = estado_sig

lle = suma_lyapunov / ((pasos - transitorio) * dt_lyap)
tiempo_lyapunov = 1.0 / lle if lle > 0 else float('inf')

t_lle = np.array([
    (transitorio + i) * dt_lyap for i in range(len(historial_lle))
])


# ─────────────────────────────────────────────
# 5. RESULTADOS EN CONSOLA
# ─────────────────────────────────────────────

print("=" * 55)
print("  SISTEMA DE LORENZ — ANÁLISIS DE CAOS")
print("=" * 55)
print(f"  Parámetros:  σ={sigma}  ρ={rho}  β={beta:.6f}")
print(f"  Perturbación inicial: ε = {epsilon}")
print(f"  Pasos totales: {pasos}  |  Transitorio descartado: {transitorio}")
print("-" * 55)
print(f"  Exponente máximo de Lyapunov  λ = {lle:.6f}")
print(f"  Tiempo de Lyapunov          1/λ = {tiempo_lyapunov:.4f}")
print("-" * 55)
if lle > 0:
    print("  → Sistema CAÓTICO (λ > 0)")
    print("     Las trayectorias cercanas divergen exponencialmente.")
    print(f"     La predictibilidad se pierde en ~{tiempo_lyapunov:.1f} unidades de tiempo.")
else:
    print("  → Sistema ESTABLE o PERIÓDICO (λ ≤ 0)")
    print("     Las trayectorias cercanas permanecen juntas.")
print("=" * 55)


# ─────────────────────────────────────────────
# 6. FIGURAS
# ─────────────────────────────────────────────

fig = plt.figure(figsize=(16, 10))
fig.suptitle(
    f"Sistema de Lorenz  |  σ={sigma}  ρ={rho}  β={beta:.4f}  |  λ={lle:.4f}",
    fontsize=13, y=0.98
)

# ── 6.1 Atractor 3D ──────────────────────────
ax1 = fig.add_subplot(231, projection='3d')
ax1.plot(xA, yA, zA, color='#378ADD', alpha=0.6, linewidth=0.6, label='Trayectoria A')
ax1.plot(xB, yB, zB, color='#E24B4A', alpha=0.4, linewidth=0.6, label='Trayectoria B')
ax1.set_title('Atractor de Lorenz (3D)', fontsize=10)
ax1.set_xlabel('X', fontsize=8); ax1.set_ylabel('Y', fontsize=8); ax1.set_zlabel('Z', fontsize=8)
ax1.tick_params(labelsize=7)
ax1.legend(fontsize=8)

# ── 6.2 Proyección XZ ────────────────────────
ax2 = fig.add_subplot(232)
ax2.plot(xA, zA, color='#378ADD', alpha=0.5, linewidth=0.4)
ax2.plot(xB, zB, color='#E24B4A', alpha=0.4, linewidth=0.4)
ax2.set_title('Proyección XZ', fontsize=10)
ax2.set_xlabel('X', fontsize=8); ax2.set_ylabel('Z', fontsize=8)
ax2.tick_params(labelsize=7); ax2.grid(True, alpha=0.3)

# ── 6.3 Convergencia de λ ────────────────────
ax3 = fig.add_subplot(233)
ax3.plot(t_lle, historial_lle, color='#7F77DD', linewidth=1.2)
ax3.axhline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
ax3.axhline(lle, color='#E24B4A', linestyle=':', linewidth=1.0,
            label=f'λ final = {lle:.4f}')
ax3.set_title('Convergencia del exponente de Lyapunov', fontsize=10)
ax3.set_xlabel('Tiempo (excluye transitorio)', fontsize=8)
ax3.set_ylabel('λ(t)', fontsize=8)
ax3.legend(fontsize=8); ax3.tick_params(labelsize=7); ax3.grid(True, alpha=0.3)

# ── 6.4 Evolución temporal X ─────────────────
ax4 = fig.add_subplot(234)
ax4.plot(tiempo, xA, color='#378ADD', linewidth=0.9, label='Trayectoria A')
ax4.plot(tiempo, xB, color='#E24B4A', linewidth=0.9, linestyle='--',
         alpha=0.85, label='Trayectoria B')
if lle > 0 and tiempo_lyapunov < t_end:
    ax4.axvline(tiempo_lyapunov, color='gray', linestyle=':',
                linewidth=1.2, label=f'T_Lyapunov ≈ {tiempo_lyapunov:.1f}')
ax4.set_title('Evolución temporal de X', fontsize=10)
ax4.set_xlabel('Tiempo', fontsize=8); ax4.set_ylabel('x(t)', fontsize=8)
ax4.legend(fontsize=8); ax4.tick_params(labelsize=7); ax4.grid(True, alpha=0.3)

# ── 6.5 log(distancia) entre trayectorias ────
ax5 = fig.add_subplot(235)
ax5.plot(tiempo, log_distancia, color='#D85A30', linewidth=1.0)
if lle > 0:
    # línea de referencia con pendiente = λ
    t0_ref = tiempo[np.argmax(log_distancia > -30)]
    ax5.plot(tiempo, np.log(epsilon) + lle * tiempo,
             color='gray', linestyle='--', linewidth=1.0,
             label=f'pendiente teórica λ={lle:.3f}')
ax5.set_title('log(distancia |A−B|)', fontsize=10)
ax5.set_xlabel('Tiempo', fontsize=8); ax5.set_ylabel('log(|A−B|)', fontsize=8)
ax5.legend(fontsize=8); ax5.tick_params(labelsize=7); ax5.grid(True, alpha=0.3)

# ── 6.6 Proyección YZ ────────────────────────
ax6 = fig.add_subplot(236)
ax6.plot(yA, zA, color='#378ADD', alpha=0.5, linewidth=0.4)
ax6.plot(yB, zB, color='#E24B4A', alpha=0.4, linewidth=0.4)
ax6.set_title('Proyección YZ', fontsize=10)
ax6.set_xlabel('Y', fontsize=8); ax6.set_ylabel('Z', fontsize=8)
ax6.tick_params(labelsize=7); ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()