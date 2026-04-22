import numpy as np
from scipy.integrate import solve_bvp
import matplotlib.pyplot as plt
from numba import njit, prange
#=================================================
# 1. DATOS
N = 100  # Nodos en la dirección X 
M = 50   # Nodos en la dirección Y 
dx= 0.01
dy= 0.005
U_inf=1
nu= 0.001
x0= 0.1
Re=(U_inf*x0)/nu
alpha=1
gamma=1
kappa=1
max_iter=2000
tolerancia = 1e-4 # Criterio de convergencia
#====================================================
# 2. Matrices de tamaño N x M llenas de ceros
ux = np.zeros((N+1, M+1))  # Campo de velocidades en X
uy = np.zeros((N+1, M+1))  # Campo de velocidades en Y
wz = np.zeros((N+1, M+1))  # Campo de vorticidad z
def generar_inlet_blasius(M, dy, U_inf, nu, x0, plot=False):
    def blasius_edo(eta, y):
        f = y[0]
        f_prime = y[1]
        f_double_prime = y[2]
        return np.vstack((f_prime, f_double_prime, -0.5 * f * f_double_prime))

    def condiciones_frontera(ya, yb):
        return np.array([ya[0], ya[1], yb[1] - 1.0])

 # =================================================================
    # 3. EL ARREGLO: MALLA INICIAL DINÁMICA
    # =================================================================
    # Calculamos la altura máxima de la malla física
    y_max = (M ) * dy
    
    # Calculamos a qué valor de eta corresponde esa altura máxima
    eta_malla_max = y_max * np.sqrt(U_inf / (nu * x0))
    
    # Aseguramos que el solver cubra toda tu malla (o mínimo 10 para no fallar)
    eta_max = max(10.0, eta_malla_max + 2.0) 
    
    eta_inicial = np.linspace(0, eta_max, int(eta_max * 50)) # Ajustamos los puntos
    y_inicial = np.zeros((3, eta_inicial.size))
    
    y_inicial[0, :] = eta_inicial - 1 + np.exp(-eta_inicial)  
    y_inicial[1, :] = 1 - np.exp(-eta_inicial)                
    y_inicial[2, :] = np.exp(-eta_inicial)                  

    solucion = solve_bvp(blasius_edo, condiciones_frontera, eta_inicial, y_inicial, max_nodes=int(M/dy)*10)
    
    if not solucion.success:
        raise RuntimeError(f"El solver de Blasius no convergió: {solucion.message}")

    y_fisico = np.arange(0, M+1) * dy
    eta_nodos = y_fisico * np.sqrt(U_inf / (nu * x0))
    
    f_eval = solucion.sol(eta_nodos)[0]
    fp_eval = solucion.sol(eta_nodos)[1]
    fpp_eval = solucion.sol(eta_nodos)[2]

    vx_inlet = U_inf * fp_eval
    vy_inlet = 0.5 * np.sqrt(nu * U_inf / x0) * (eta_nodos * fp_eval - f_eval)
    wz_inlet = -U_inf * np.sqrt(U_inf / (nu * x0)) * fpp_eval

    vx_inlet[0] = 0.0
    vy_inlet[0] = 0.0

    if plot:
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 3, 1)
        plt.plot(y_fisico, vx_inlet, 'b.-')
        plt.title('Velocidad vx')
        plt.xlabel('y (m)')
        plt.grid(True)
        
        plt.subplot(1, 3, 2)
        plt.plot(y_fisico, vy_inlet , 'g.-')
        plt.title('Velocidad vy')
        plt.grid(True)
        
        plt.subplot(1, 3, 3)
        plt.plot(y_fisico, wz_inlet, 'r.-')
        plt.title('Vorticidad wz')
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()  # ESTA es la línea que detiene el código y muestra la ventana

    return vx_inlet, vy_inlet, wz_inlet
@njit(parallel=True)
def construir_matrices_wz_m0(N, dx, dy, uy, wz):
    
    # =================================================================
    # 1. MATRIZ DE COEFICIENTES: A_m0
    # =================================================================
    A_wz_m0 = np.zeros((N, N))
    
    A_wz_m0[0, 0] = 3/4; A_wz_m0[0, 1] = 1/8
    A_wz_m0[1, 0] = -12/7; A_wz_m0[1, 1] = 9/7; A_wz_m0[1, 3] = 1/28
    
    for i in prange(2, N - 2):
        A_wz_m0[i, i-2] = 11/28
        A_wz_m0[i, i-1] = -12/7
        A_wz_m0[i, i]   = 9/7
        A_wz_m0[i, i+2] = 1/28
        
    A_wz_m0[N-2, N-4] = 11/28; A_wz_m0[N-2, N-3] = -12/7; A_wz_m0[N-2, N-2] = 39/28; A_wz_m0[N-2, N-1] = -1/14
    A_wz_m0[N-1, N-4] = 1/2; A_wz_m0[N-1, N-3] = -1; A_wz_m0[N-1, N-2] = -1/2; A_wz_m0[N-1, N-1] = 1
    
    A_wz_m0 = A_wz_m0 / dx

    # =================================================================
    # 2. VECTOR DE TÉRMINOS CONOCIDOS: B_m0
    # =================================================================
    B_wz_m0 = np.zeros(N)
    
    # Llamamos a las primeras 5 columnas del campo vy para todos los nodos n
    for i in prange (N):
        n=i+1
        B_wz_m0[i] = (-415 * uy[n, 0] + 
                 576 * uy[n, 1] - 
                 216 * uy[n, 2] + 
                  64 * uy[n, 3] - 
                   9 * uy[n, 4]) / (72 * dy**2)
        
    # Ajustamos los primeros dos renglones con el valor de la vorticidad en la entrada [0, 0]
    B_wz_m0[0] += (7 * wz[0, 0]) / (8 * dx)
    B_wz_m0[1] -= (11 * wz[0, 0]) / (28 * dx)
    
    return A_wz_m0, B_wz_m0
@njit(parallel=True)
def construir_matrices_wz_m1(N, dx, dy, Re, ux, uy, wz):
    # =================================================================
    # 1. MATRIZ DE COEFICIENTES: A_m1
    # =================================================================
    A_wz_m1 = np.zeros((N, N))
    
    # Fila i=0 (Entrada, n=1)
    A_wz_m1[0, 0] = 2/(Re*dx**2) + 5/(4*dy**2) - 13*uy[1, 1]/(12*dy)
    A_wz_m1[0, 1] = -1/(Re*dx**2) + ux[1, 1]/(2*dx)
    
    # Fila i=1 (n=2)
    A_wz_m1[1, 0] = -4/(3*Re*dx**2) - 2*ux[2, 1]/(3*dx)
    A_wz_m1[1, 1] = 5/(2*Re*dx**2) + 5/(4*dy**2) - 13*uy[2, 1]/(12*dy)
    A_wz_m1[1, 2] = -4/(3*Re*dx**2) + 2*ux[2, 1]/(3*dx)
    A_wz_m1[1, 3] = 1/(12*Re*dx**2) - ux[2, 1]/(12*dx)
    
    # Fila i=2 (n=3)
    A_wz_m1[2, 0] = 1/(12*Re*dx**2) + 3*ux[3, 1]/(20*dx)
    A_wz_m1[2, 1] = -4/(3*Re*dx**2) - 3*ux[3, 1]/(4*dx)
    A_wz_m1[2, 2] = 5/(2*Re*dx**2) + 5/(4*dy**2) - 13*uy[2, 1]/(12*dy)
    A_wz_m1[2, 3] = -4/(3*Re*dx**2) + 3*ux[3, 1]/(4*dx)
    A_wz_m1[2, 4] = 1/(12*Re*dx**2) - 3*ux[3, 1]/(20*dx)
    A_wz_m1[2, 5] = ux[3, 1]/(60*dx)
    
    # Fila i=3 (n=4)
    A_wz_m1[3, 0] = -4*ux[3, 1]/(105*dx)
    A_wz_m1[3, 1] = 1/(12*Re*dx**2) + ux[4, 1]/(5*dx)
    A_wz_m1[3, 2] = -4/(3*Re*dx**2) - 4*ux[4, 1]/(5*dx)
    A_wz_m1[3, 3] = 5/(2*Re*dx**2) + 5/(4*dy**2) - 13*uy[4, 1]/(12*dy)
    A_wz_m1[3, 4] = -4/(3*Re*dx**2) + 4*ux[4, 1]/(5*dx)
    A_wz_m1[3, 5] = 1/(12*Re*dx**2) - ux[4, 1]/(5*dx)
    A_wz_m1[3, 6] = 4*ux[4, 1]/(105*dx)
    A_wz_m1[3, 7] = -ux[4, 1]/(280*dx)
    
    # Filas Interiores: i=4 hasta N-5
    for i in prange(4, N - 4):
        A_wz_m1[i, i-4] = ux[i+1, 1]/(280*dx)
        A_wz_m1[i, i-3] = -4*ux[i+1, 1]/(105*dx)
        A_wz_m1[i, i-2] = 1/(12*Re*dx**2) + ux[i+1, 1]/(5*dx)
        A_wz_m1[i, i-1] = -4/(3*Re*dx**2) - 4*ux[i+1, 1]/(5*dx)
        A_wz_m1[i, i]   = 5/(2*Re*dx**2) + 5/(4*dy**2) - 13*uy[i+1, 1]/(12*dy)
        A_wz_m1[i, i+1] = -4/(3*Re*dx**2) + 4*ux[i+1, 1]/(5*dx)
        A_wz_m1[i, i+2] = 1/(12*Re*dx**2) - ux[i+1, 1]/(5*dx)
        A_wz_m1[i, i+3] = 4*ux[i+1, 1]/(105*dx)
        A_wz_m1[i, i+4] = -ux[i+1, 1]/(280*dx)
        
    # Fila N-4 (n=Nmax-3)
    A_wz_m1[N-4, N-7] = -ux[N-3, 1]/(60*dx)
    A_wz_m1[N-4, N-6] = 1/(12*Re*dx**2) + 3*ux[N-3, 1]/(20*dx)
    A_wz_m1[N-4, N-5] = -4/(3*Re*dx**2) - 3*ux[N-3, 1]/(4*dx)
    A_wz_m1[N-4, N-4] = 5/(2*Re*dx**2) + 5/(4*dy**2) - 13*uy[N-3, 1]/(12*dy)
    A_wz_m1[N-4, N-3] = -4/(3*Re*dx**2) + 3*ux[N-3, 1]/(4*dx)
    A_wz_m1[N-4, N-2] = 1/(12*Re*dx**2) - 3*ux[N-3, 1]/(20*dx)
    A_wz_m1[N-4, N-1] = ux[N-4, 1]/(60*dx)
    
    # Fila N-3 (n=Nmax-2)
    A_wz_m1[N-3, N-5] = 1/(12*Re*dx**2) + ux[N-2, 1]/(12*dx)
    A_wz_m1[N-3, N-4] = -4/(3*Re*dx**2) - 2*ux[N-2, 1]/(3*dx)
    A_wz_m1[N-3, N-3] = 5/(2*Re*dx**2) + 5/(4*dy**2) - 13*uy[N-2, 1]/(12*dy)
    A_wz_m1[N-3, N-2] = -4/(3*Re*dx**2) + 2*ux[N-2, 1]/(3*dx)
    A_wz_m1[N-3, N-1] = 1/(12*Re*dx**2) - ux[N-2, 1]/(12*dx)

    # Fila N-2 (n=Nmax-1)
    A_wz_m1[N-2, N-4] = 1/(11*Re*dx**2) + 5*ux[N-1, 1]/(66*dx)
    A_wz_m1[N-2, N-3] = -15/(11*Re*dx**2) - 7*ux[N-1, 1]/(11*dx)
    A_wz_m1[N-2, N-2] = 27/(11*Re*dx**2) + 5/(4*dy**2) + ux[N-1, 1]/(22*dx) - 13*uy[N-1, 1]/(12*dy)
    A_wz_m1[N-2, N-1] = -(13 + dx**2)/(11*Re*dx**2) + (34 + 6*dx**2)*ux[N-1, 1]/(66*dx)
    
    # Fila N-1 (Salida, n=Nmax)
    A_wz_m1[N-1, N-4] = -2*ux[N, 1]/(33*dx)
    A_wz_m1[N-1, N-3] = 9*ux[N, 1]/(22*dx)
    A_wz_m1[N-1, N-2] = -18*ux[N, 1]/(11*dx)
    A_wz_m1[N-1, N-1] = 2/Re + 5/(4*dy**2) + (85 - 18*dx**2)*ux[N, 1]/(66*dx) - 13*uy[N, 1]/(12*dy)

    # =================================================================
    # 2. VECTOR DE TÉRMINOS CONOCIDOS: B_m1
    # =================================================================
    B_wz_m1 = np.zeros(N)
    
    # Patrón base vectorizado para todos los nodos 'n' usando las columnas m correspondientes
    
    for i in prange (N):
        n=i+1
        B_wz_m1[i]= (
        wz[n,0] * (5/(6*dy**2) + uy[n, 1]/(5*dy)) +
        wz[n,2] * (-1/(3*dy**2)  - 2*uy[n, 1]/dy) +
        wz[n,3] * (7/(6*dy**2) + uy[n, 1]/dy) +
        wz[n,4] * (-1/(2*dy**2)  - uy[n, 1]/(3*dy)) +
        wz[n,5] * (+1/(12*dy**2) + uy[n, 1]/(20*dy)))
    
    # Correcciones de la condición de entrada (wz[0, 1]) para los primeros 4 renglones
    B_wz_m1[0] -= wz[0, 1] * (-1/(Re*dx**2) - ux[1, 1]/(2*dx))
    B_wz_m1[1] -= wz[0, 1] * (1/(12*Re*dx**2) + ux[2, 1]/(12*dx))
    B_wz_m1[2] -= wz[0, 1] * (-ux[3, 1]/(60*dx))
    B_wz_m1[3] -= wz[0, 1] * (ux[4, 1]/(280*dx))
    
    return A_wz_m1, B_wz_m1
@njit(parallel=True)
def construir_matrices_ux_m1(N, Re, dx, dy, alpha, gamma, kappa, ux, wz):
    # Inicializamos la matriz A y el vector B
    A_ux_m1 = np.zeros((N, N))
    B_ux_m1 = np.zeros(N)

    # ====================================================================
    # 1. ENSAMBLE DE LA MATRIZ A_ux
    # ====================================================================
    A_ux_m1[0, 0] = -(2 / (Re * dx**2)) - 80 / (19 * dy**2)
    A_ux_m1[0, 1] = 1 / (Re * dx**2)

    A_ux_m1[1, 0] = 4 / (3 * Re * dx**2)
    A_ux_m1[1, 1] = -(5 / (2 * Re * dx**2)) - 80 / (19 * dy**2)
    A_ux_m1[1, 2] = 4 / (3 * Re * dx**2)
    A_ux_m1[1, 3] = -(1 / (12 * Re * dx**2))

    for i in prange(2, N - 2):
        A_ux_m1[i, i-2] = -(1 / (12 * Re * dx**2))
        A_ux_m1[i, i-1] = 4 / (3 * Re * dx**2)
        A_ux_m1[i, i]   = -(5 / (2 * Re * dx**2)) - 80 / (19 * dy**2)
        A_ux_m1[i, i+1] = 4 / (3 * Re * dx**2)
        A_ux_m1[i, i+2] = -(1 / (12 * Re * dx**2))

    A_ux_m1[N-2, N-4] = -(1 / (11 * Re * dx**2))
    A_ux_m1[N-2, N-3] = 15 / (11 * Re * dx**2)
    A_ux_m1[N-2, N-2] = -(27 / (11 * Re * dx**2)) - 80 / (19 * dy**2)
    A_ux_m1[N-2, N-1] = (13 + alpha**2 * dx**2) / (11 * Re * dx**2)

    A_ux_m1[N-1, N-1] = -(80 / (19 * dy**2)) + (-alpha**2 - gamma**2 * kappa**2) / Re

    # ====================================================================
    # 2. ENSAMBLE DEL VECTOR B_ux
    # ====================================================================
    for i in prange(N):
        n = i + 1  # Desfase para los índices de las matrices maestras
        
        B_ux_m1[i] = (
            -(257 * ux[n, 0]) / (114 * dy**2) -
            (42 * ux[n, 2]) / (19 * dy**2) +
            (16 * ux[n, 3]) / (57 * dy**2) -
            (ux[n, 4]) / (38 * dy**2) -
            (-12 * wz[n, 0] - 65 * wz[n, 1] + 120 * wz[n, 2] - 60 * wz[n, 3] + 20 * wz[n, 4] - 3 * wz[n, 5]) / (60 * dy)
        )
        
    B_ux_m1[0] -= ux[0, 1] / (Re * dx**2)
    B_ux_m1[1] += ux[0, 1] / (12 * Re * dx**2)
    return A_ux_m1, B_ux_m1
@njit(parallel=True)
def construir_matrices_uy_m1(N, Re, dx, dy, alpha, uy, wz, gamma, kappa):
    A_uy_m1 = np.zeros((N, N))
    B_uy_m1 = np.zeros(N)

    # ====================================================================
    # 1. ENSAMBLE DE LA MATRIZ A_uy_m1
    # ====================================================================
    A_uy_m1[0, 0] = -(2 / (Re * dx**2)) - 80 / (19 * dy**2)
    A_uy_m1[0, 1] = 1 / (Re * dx**2)

    A_uy_m1[1, 0] = 4 / (3 * Re * dx**2)
    A_uy_m1[1, 1] = -(5 / (2 * Re * dx**2)) - 80 / (19 * dy**2)
    A_uy_m1[1, 2] = 4 / (3 * Re * dx**2)
    A_uy_m1[1, 3] = -(1 / (12 * Re * dx**2))

    for i in prange(2, N - 2):
        A_uy_m1[i, i-2] = -(1 / (12 * Re * dx**2))
        A_uy_m1[i, i-1] = 4 / (3 * Re * dx**2)
        A_uy_m1[i, i]   = -(5 / (2 * Re * dx**2)) - 80 / (19 * dy**2)
        A_uy_m1[i, i+1] = 4 / (3 * Re * dx**2)
        A_uy_m1[i, i+2] = -(1 / (12 * Re * dx**2))

    A_uy_m1[N-2, N-4] = -(1 / (11 * Re * dx**2))
    A_uy_m1[N-2, N-3] = 15 / (11 * Re * dx**2)
    A_uy_m1[N-2, N-2] = -(27 / (11 * Re * dx**2)) - 80 / (19 * dy**2)
    A_uy_m1[N-2, N-1] = (13 + alpha**2 * dx**2) / (11 * Re * dx**2)
    A_uy_m1[N-1, N-1] = -(80 / (19 * dy**2)) + (-alpha**2 - gamma**2 * kappa**2) / Re


    # ====================================================================
    # 2. ENSAMBLE DEL VECTOR B_uy_m1 (Optimizado sin if-elif)
    # ====================================================================
    
    # A) Términos de derivadas en Y (Comunes para todos los nodos n)
    for i in prange(N):
        n = i + 1
        B_uy_m1[i] = (
            -(257 * uy[n, 0]) / (114 * dy**2) -
            (42 * uy[n, 2]) / (19 * dy**2) +
            (16 * uy[n, 3]) / (57 * dy**2) -
            (uy[n, 4]) / (38 * dy**2)
        )

    # B) Frontera IZQUIERDA (x=0) y sus derivadas de wz
    # i=0 (n=1)
    B_uy_m1[0] += (-wz[0, 1] + wz[2, 1]) / (2 * dx) - uy[0, 1] / (Re * dx**2)
    
    # i=1 (n=2)
    B_uy_m1[1] += (wz[0, 1] - 8*wz[1, 1] + 8*wz[3, 1] - wz[4, 1]) / (12 * dx) + uy[0, 1] / (12 * Re * dx**2)
    
    # i=2 (n=3)
    B_uy_m1[2] += (-wz[0, 1] + 9*wz[1, 1] - 45*wz[2, 1] + 45*wz[4, 1] - 9*wz[5, 1] + wz[6, 1]) / (60 * dx)


    # C) Términos CENTRALES de la derivada de wz en X (Patrón que se repite)
    for i in prange(3, N - 4):
        n = i + 1
        B_uy_m1[i] += (3*wz[n-4, 1] - 32*wz[n-3, 1] + 168*wz[n-2, 1] - 672*wz[n-1, 1] + 
                       672*wz[n+1, 1] - 168*wz[n+2, 1] + 32*wz[n+3, 1] - 3*wz[n+4, 1]) / (840 * dx)


    # D) Frontera DERECHA (x=L) y sus derivadas de wz
    # i=N-4 (n=N-3)
    n = N - 3
    B_uy_m1[N-4] += (-wz[n-3, 1] + 9*wz[n-2, 1] - 45*wz[n-1, 1] + 45*wz[n+1, 1] - 9*wz[n+2, 1] + wz[n+3, 1]) / (60 * dx)
    
    # i=N-3 (n=N-2)
    n = N - 2
    B_uy_m1[N-3] += (wz[n-2, 1] - 8*wz[n-1, 1] + 8*wz[n+1, 1] - wz[n+2, 1]) / (12 * dx)
    
    # i=N-2 (n=N-1)
    n = N - 1
    B_uy_m1[N-2] += (5*wz[n-3, 1] - 42*wz[n-2, 1] + 3*wz[n-1, 1] + (34 + 6*alpha**2 * dx**2)*wz[N, 1]) / (66 * dx)
    
    # i=N-1 (n=N)
    n = N
    B_uy_m1[N-1] += (-4*wz[n-3, 1] + 27*wz[n-2, 1] - 108*wz[n-1, 1] + (85 - 18*alpha**2 * dx**2)*wz[N, 1]) / (66 * dx)

    return A_uy_m1, B_uy_m1
@njit(parallel=True)
def construir_matrices_wz_mg(N, m, Re, dx, dy, ux, uy, wz):
    A_wz_mg = np.zeros((N, N))
    B_wz_mg = np.zeros(N)

    # ====================================================================
    # 1. ENSAMBLE DE LA MATRIZ A_wz_mg (Sin 'for' en las fronteras)
    # ====================================================================
    
    # Fila i=0 (n=1)
    A_wz_mg[0, 0] = 2 / (Re * dx**2) + 5 / (2 * dy**2)
    A_wz_mg[0, 1] = -1 / (Re * dx**2) + ux[1, m] / (2 * dx)

    # Fila i=1 (n=2)
    A_wz_mg[1, 0] = -4 / (3 * Re * dx**2) - 2 * ux[2, m] / (3 * dx)
    A_wz_mg[1, 1] = 5 / (2 * Re * dx**2) + 5 / (2 * dy**2)
    A_wz_mg[1, 2] = -4 / (3 * Re * dx**2) + 2 * ux[2, m] / (3 * dx)
    A_wz_mg[1, 3] = 1 / (12 * Re * dx**2) - ux[2, m] / (12 * dx)

    # Fila i=2 (n=3)
    A_wz_mg[2, 0] = 1 / (12 * Re * dx**2) + 3 * ux[3, m] / (20 * dx)
    A_wz_mg[2, 1] = -4 / (3 * Re * dx**2) - 3 * ux[3, m] / (4 * dx)
    A_wz_mg[2, 2] = 5 / (2 * Re * dx**2) + 5 / (2 * dy**2)
    A_wz_mg[2, 3] = -4 / (3 * Re * dx**2) + 3 * ux[3, m] / (4 * dx)
    A_wz_mg[2, 4] = 1 / (12 * Re * dx**2) - 3 * ux[3, m] / (20 * dx)
    A_wz_mg[2, 5] = ux[3, m] / (60 * dx)

    # Fila i=3 (n=4)
    A_wz_mg[3, 0] = -4 * ux[4, m] / (105 * dx)
    A_wz_mg[3, 1] = 1 / (12 * Re * dx**2) + ux[4, m] / (5 * dx)
    A_wz_mg[3, 2] = -4 / (3 * Re * dx**2) - 4 * ux[4, m] / (5 * dx)
    A_wz_mg[3, 3] = 5 / (2 * Re * dx**2) + 5 / (2 * dy**2)
    A_wz_mg[3, 4] = -4 / (3 * Re * dx**2) + 4 * ux[4, m] / (5 * dx)
    A_wz_mg[3, 5] = 1 / (12 * Re * dx**2) - ux[4, m] / (5 * dx)
    A_wz_mg[3, 6] = 4 * ux[4, m] / (105 * dx)
    A_wz_mg[3, 7] = -ux[4, m] / (280 * dx)

    # Filas centrales (Patrón repetitivo de 9 puntos)
    for i in prange(4, N - 4):
        n = i + 1
        A_wz_mg[i, i-4] = ux[n, m] / (280 * dx)
        A_wz_mg[i, i-3] = -4 * ux[n, m] / (105 * dx)
        A_wz_mg[i, i-2] = 1 / (12 * Re * dx**2) + ux[n, m] / (5 * dx)
        A_wz_mg[i, i-1] = -4 / (3 * Re * dx**2) - 4 * ux[n, m] / (5 * dx)
        A_wz_mg[i, i]   = 5 / (2 * Re * dx**2) + 5 / (2 * dy**2)
        A_wz_mg[i, i+1] = -4 / (3 * Re * dx**2) + 4 * ux[n, m] / (5 * dx)
        A_wz_mg[i, i+2] = 1 / (12 * Re * dx**2) - ux[n, m] / (5 * dx)
        A_wz_mg[i, i+3] = 4 * ux[n, m] / (105 * dx)
        A_wz_mg[i, i+4] = -ux[n, m] / (280 * dx)

    # Fila i=N-4 (n=N-3)
    A_wz_mg[N-4, N-7] = -ux[N-3, m] / (60 * dx)
    A_wz_mg[N-4, N-6] = 1 / (12 * Re * dx**2) + 3 * ux[N-3, m] / (20 * dx)
    A_wz_mg[N-4, N-5] = -4 / (3 * Re * dx**2) - 3 * ux[N-3, m] / (4 * dx)
    A_wz_mg[N-4, N-4] = 5 / (2 * Re * dx**2) + 5 / (2 * dy**2)
    A_wz_mg[N-4, N-3] = -4 / (3 * Re * dx**2) + 3 * ux[N-3, m] / (4 * dx)
    A_wz_mg[N-4, N-2] = 1 / (12 * Re * dx**2) - 3 * ux[N-3, m] / (20 * dx)
    A_wz_mg[N-4, N-1] = ux[N-3, m] / (60 * dx)

    # Fila i=N-3 (n=N-2)
    A_wz_mg[N-3, N-5] = 1 / (12 * Re * dx**2) + ux[N-2, m] / (12 * dx)
    A_wz_mg[N-3, N-4] = -4 / (3 * Re * dx**2) - 2 * ux[N-2, m] / (3 * dx)
    A_wz_mg[N-3, N-3] = 5 / (2 * Re * dx**2) + 5 / (2 * dy**2)
    A_wz_mg[N-3, N-2] = -4 / (3 * Re * dx**2) + 2 * ux[N-2, m] / (3 * dx)
    A_wz_mg[N-3, N-1] = 1 / (12 * Re * dx**2) - ux[N-2, m] / (12 * dx)

    # Fila i=N-2 (n=N-1)
    A_wz_mg[N-2, N-4] = 1 / (11 * Re * dx**2) + 5 * ux[N-1, m] / (66 * dx)
    A_wz_mg[N-2, N-3] = -15 / (11 * Re * dx**2) - 7 * ux[N-1, m] / (11 * dx)
    A_wz_mg[N-2, N-2] = 27 / (11 * Re * dx**2) + 5 / (2 * dy**2) + ux[N-1, m] / (22 * dx)
    A_wz_mg[N-2, N-1] = -(13 + dx**2) / (11 * Re * dx**2) + (34 + 6 * dx**2) * ux[N-1, m] / (66 * dx)

    # Fila i=N-1 (n=N)
    A_wz_mg[N-1, N-4] = -2 * ux[N, m] / (33 * dx)
    A_wz_mg[N-1, N-3] = 9 * ux[N, m] / (22 * dx)
    A_wz_mg[N-1, N-2] = -18 * ux[N, m] / (11 * dx)
    A_wz_mg[N-1, N-1] = 2 / Re + 5 / (2 * dy**2) + (85 - 18 * dx**2) * ux[N, m] / (66 * dx)




    # ====================================================================
    # 2. ENSAMBLE DEL VECTOR B_wz_mg
    # ====================================================================
    
    # Términos generales de derivadas en Y (comunes para todo el dominio)
    for i in prange(N):
        n = i + 1
        B_wz_mg[i] = (
            -wz[n, m-2] / (12 * dy**2) 
            + 4 * wz[n, m-1] / (3 * dy**2) 
            + 4 * wz[n, m+1] / (3 * dy**2) 
            - uy[n, m] * (wz[n, m-2] - 8 * wz[n, m-1] + 8 * wz[n, m+1] - wz[n, m+2]) / (12 * dy) 
            - wz[n, m+2] / (12 * dy**2)
        )

    # Agregamos las correcciones asimétricas de la frontera izquierda (n=0)
    # Directamente a los índices correspondientes, sin condicionales extra.
    B_wz_mg[0] += wz[0, m] / (Re * dx**2) + (ux[1, m] * wz[0, m]) / (2 * dx)
    B_wz_mg[1] += -wz[0, m] / (12 * Re * dx**2) - (ux[2, m] * wz[0, m]) / (12 * dx)
    B_wz_mg[2] += (ux[3, m] * wz[0, m]) / (60 * dx)
    B_wz_mg[3] += -(ux[4, m] * wz[0, m]) / (280 * dx)

    return A_wz_mg, B_wz_mg
@njit(parallel=True)
def construir_matrices_ux_mg(N, m, Re, dx, dy, alpha, gamma, kappa, ux, wz):
    A_ux_mg = np.zeros((N, N))
    B_ux_mg = np.zeros(N)

    # ====================================================================
    # 1. ENSAMBLE DE LA MATRIZ A_ux_mg (Sin 'for' en las fronteras)
    # ====================================================================
    
    # Fila i=0 (n=1)
    A_ux_mg[0, 0] = -(2 / (Re * dx**2)) - 5 / (2 * dy**2)
    A_ux_mg[0, 1] = 1 / (Re * dx**2)

    # Fila i=1 (n=2)
    A_ux_mg[1, 0] = 4 / (3 * Re * dx**2)
    A_ux_mg[1, 1] = -(5 / (2 * Re * dx**2)) - 5 / (2 * dy**2)
    A_ux_mg[1, 2] = 4 / (3 * Re * dx**2)
    A_ux_mg[1, 3] = -(1 / (12 * Re * dx**2))

    # Filas centrales (Patrón repetitivo de 5 puntos pentadiagonal)
    for i in prange(2, N - 2):
        A_ux_mg[i, i-2] = -(1 / (12 * Re * dx**2))
        A_ux_mg[i, i-1] = 4 / (3 * Re * dx**2)
        A_ux_mg[i, i]   = -(5 / (2 * Re * dx**2)) - 5 / (2 * dy**2)
        A_ux_mg[i, i+1] = 4 / (3 * Re * dx**2)
        A_ux_mg[i, i+2] = -(1 / (12 * Re * dx**2))

    # Fila i=N-2 (n=N-1)
    A_ux_mg[N-2, N-4] = -(1 / (11 * Re * dx**2))
    A_ux_mg[N-2, N-3] = 15 / (11 * Re * dx**2)
    A_ux_mg[N-2, N-2] = -(27 / (11 * Re * dx**2)) - 5 / (2 * dy**2)
    A_ux_mg[N-2, N-1] = (13 + alpha**2 * dx**2) / (11 * Re * dx**2)

    # Fila i=N-1 (n=N)
    A_ux_mg[N-1, N-1] = -(5 / (2 * dy**2)) + (-alpha**2 - gamma**2 * kappa**2) / Re


    # ====================================================================
    # 2. ENSAMBLE DEL VECTOR B_ux_mg
    # ====================================================================
    
    # Términos generales de derivadas en Y (comunes para todo el dominio)
    for i in prange(N):
        n = i + 1
        
        B_ux_mg[i] = (
            + ux[n, m-2] / (12 * dy**2) 
            - (4 * ux[n, m-1]) / (3 * dy**2) 
            - (4 * ux[n, m+1]) / (3 * dy**2) 
            + ux[n, m+2] / (12 * dy**2) 
            - (wz[n, m-2] - 8 * wz[n, m-1] + 8 * wz[n, m+1] - wz[n, m+2]) / (12 * dy)
        )

    # Agregamos las correcciones asimétricas de la frontera izquierda (n=0)
    # Directamente a los índices 0 y 1, que corresponden a n=1 y n=2
    B_ux_mg[0] -= ux[0, m] / (Re * dx**2)
    B_ux_mg[1] += ux[0, m] / (12 * Re * dx**2)

    return A_ux_mg, B_ux_mg
@njit(parallel=True)
def construir_matrices_uy_mg(N, m, Re, dx, dy, alpha, gamma, kappa, uy, wz):
    A_uy_mg = np.zeros((N, N))
    B_uy_mg = np.zeros(N)
    # ====================================================================
    # 1. ENSAMBLE DE LA MATRIZ A_uy_mg (Sin 'for' en las fronteras)
    # ====================================================================
    
    # Fila i=0 (n=1)
    A_uy_mg[0, 0] = -(2 / (Re * dx**2)) - 5 / (2 * dy**2)
    A_uy_mg[0, 1] = 1 / (Re * dx**2)

    # Fila i=1 (n=2)
    A_uy_mg[1, 0] = 4 / (3 * Re * dx**2)
    A_uy_mg[1, 1] = -(5 / (2 * Re * dx**2)) - 5 / (2 * dy**2)
    A_uy_mg[1, 2] = 4 / (3 * Re * dx**2)
    A_uy_mg[1, 3] = -(1 / (12 * Re * dx**2))

    # Filas centrales (Patrón repetitivo de 5 puntos pentadiagonal)
    for i in prange(2, N - 2):
        A_uy_mg[i, i-2] = -(1 / (12 * Re * dx**2))
        A_uy_mg[i, i-1] = 4 / (3 * Re * dx**2)
        A_uy_mg[i, i]   = -(5 / (2 * Re * dx**2)) - 5 / (2 * dy**2)
        A_uy_mg[i, i+1] = 4 / (3 * Re * dx**2)
        A_uy_mg[i, i+2] = -(1 / (12 * Re * dx**2))

    # Fila i=N-2 (n=N-1)
    A_uy_mg[N-2, N-4] = -(1 / (11 * Re * dx**2))
    A_uy_mg[N-2, N-3] = 15 / (11 * Re * dx**2)
    A_uy_mg[N-2, N-2] = -(27 / (11 * Re * dx**2)) - 5 / (2 * dy**2)
    A_uy_mg[N-2, N-1] = (13 + alpha**2 * dx**2) / (11 * Re * dx**2)

    # Fila i=N-1 (n=N)
    A_uy_mg[N-1, N-1] = -(5 / (2 * dy**2)) + (-alpha**2 - gamma**2 * kappa**2) / Re


    # ====================================================================
    # 2. ENSAMBLE DEL VECTOR B_uy_mg (Sin condicionales if-elif)
    # ====================================================================
    
    # A) Términos de derivadas en Y (Se repiten idéntico para todos los nodos n)
    for i in prange(N):
        n = i + 1
        B_uy_mg[i] = (
            uy[n, m-2] / (12 * dy**2) 
            - (4 * uy[n, m-1]) / (3 * dy**2) 
            - (4 * uy[n, m+1]) / (3 * dy**2) 
            + uy[n, m+2] / (12 * dy**2)
        )

    # B) Sumamos asimetrías de la frontera IZQUIERDA (x=0) y sus derivadas de wz
    # i=0 (n=1)

    B_uy_mg[0] -= uy[0, m] / (Re * dx**2) - (-wz[0, m] + wz[2, m]) / (2 * dx)
    
    # i=1 (n=2)

    B_uy_mg[1] -= -uy[0, m] / (12 * Re * dx**2) - (wz[0, m] - 8*wz[1, m] + 8*wz[3, m] - wz[4, m]) / (12 * dx)
    
    # i=2 (n=3)
    B_uy_mg[2] -= -(-wz[0, m] + 9*wz[1, m] - 45*wz[2, m] + 45*wz[4, m] - 9*wz[5, m] + wz[6, m]) / (60 * dx)


    # C) Términos CENTRALES de la derivada de wz en X (Patrón que se repite)
    for i in prange(3, N - 4):
        n = i + 1
        B_uy_mg[i] += -(3*wz[n-4, m] - 32*wz[n-3, m] + 168*wz[n-2, m] - 672*wz[n-1, m] + 
                        672*wz[n+1, m] - 168*wz[n+2, m] + 32*wz[n+3, m] - 3*wz[n+4, m]) / (840 * dx)


    # D) Sumamos asimetrías de la frontera DERECHA (x=L) y sus derivadas de wz
    # i=N-4 (n=N-3)
    B_uy_mg[N-4] -= -(-wz[N-6, m] + 9*wz[N-5, m] - 45*wz[N-4, m] + 45*wz[N-2, m] - 9*wz[N-1, m] + wz[N, m]) / (60 * dx)
    
    # i=N-3 (n=N-2)
    B_uy_mg[N-3] -= -(wz[N-4, m] - 8*wz[N-3, m] + 8*wz[N-1, m] - wz[N, m]) / (12 * dx)
    
    # i=N-2 (n=N-1)
    B_uy_mg[N-2] -= -(5*wz[N-3, m] - 42*wz[N-2, m] + 3*wz[N-1, m] + (34 + 6*alpha**2 * dx**2)*wz[N, m]) / (66 * dx)
    
    # i=N-1 (n=N)
    B_uy_mg[N-1] -= -(-4*wz[N-3, m] + 27*wz[N-2, m] - 108*wz[N-1, m] + (85 - 18*alpha**2 * dx**2)*wz[N, m]) / (66 * dx)

    return A_uy_mg, B_uy_mg
@njit(parallel=True)
def construir_matrices_wz_M1(N, m, Re, dx, dy, ux, uy, wz):
    # En tu esquema, m corresponde a M_max - 1 (por ejemplo, m=9)
    A_wz_M1 = np.zeros((N, N))
    B_wz_M1 = np.zeros(N)

    # ====================================================================
    # 1. ENSAMBLE DE LA MATRIZ A_wz_M1 (Sin 'for' en las fronteras)
    # ====================================================================
    
    # Fila i=0 (n=1)
    A_wz_M1[0, 0] = 2 / (Re * dx**2) + 2 / dy**2
    A_wz_M1[0, 1] = -1 / (Re * dx**2) + ux[1, m-1] / (2 * dx)

    # Fila i=1 (n=2)
    A_wz_M1[1, 0] = -4 / (3 * Re * dx**2) - 2 * ux[2, m-1] / (3 * dx)
    A_wz_M1[1, 1] = 5 / (2 * Re * dx**2) + 2 / dy**2
    A_wz_M1[1, 2] = -4 / (3 * Re * dx**2) + 2 * ux[2, m-1] / (3 * dx)
    A_wz_M1[1, 3] = 1 / (12 * Re * dx**2) - ux[2, m-1] / (12 * dx)

    # Fila i=2 (n=3)
    A_wz_M1[2, 0] = 1 / (12 * Re * dx**2) + 3 * ux[3, m-1] / (20 * dx)
    A_wz_M1[2, 1] = -4 / (3 * Re * dx**2) - 3 * ux[3, m-1] / (4 * dx)
    A_wz_M1[2, 2] = 5 / (2 * Re * dx**2) + 2 / dy**2
    A_wz_M1[2, 3] = -4 / (3 * Re * dx**2) + 3 * ux[3, m-1] / (4 * dx)
    A_wz_M1[2, 4] = 1 / (12 * Re * dx**2) - 3 * ux[3, m-1] / (20 * dx)
    A_wz_M1[2, 5] = ux[3, m-1] / (60 * dx)

    # Fila i=3 (n=4)
    A_wz_M1[3, 0] = -4 * ux[4, m-1] / (105 * dx)
    A_wz_M1[3, 1] = 1 / (12 * Re * dx**2) + ux[4, m-1] / (5 * dx)
    A_wz_M1[3, 2] = -4 / (3 * Re * dx**2) - 4 * ux[4, m-1] / (5 * dx)
    A_wz_M1[3, 3] = 5 / (2 * Re * dx**2) + 2 / dy**2
    A_wz_M1[3, 4] = -4 / (3 * Re * dx**2) + 4 * ux[4, m-1] / (5 * dx)
    A_wz_M1[3, 5] = 1 / (12 * Re * dx**2) - ux[4, m-1] / (5 * dx)
    A_wz_M1[3, 6] = 4 * ux[4, m-1] / (105 * dx)
    A_wz_M1[3, 7] = -ux[4, m-1] / (280 * dx)

    # Filas centrales (Patrón repetitivo de 9 puntos)
    for i in prange(4, N - 4):
        n = i + 1
        A_wz_M1[i, i-4] = ux[n, m-1] / (280 * dx)
        A_wz_M1[i, i-3] = -4 * ux[n, m-1] / (105 * dx)
        A_wz_M1[i, i-2] = 1 / (12 * Re * dx**2) + ux[n, m-1] / (5 * dx)
        A_wz_M1[i, i-1] = -4 / (3 * Re * dx**2) - 4 * ux[n, m-1] / (5 * dx)
        A_wz_M1[i, i]   = 5 / (2 * Re * dx**2) + 2 / dy**2
        A_wz_M1[i, i+1] = -4 / (3 * Re * dx**2) + 4 * ux[n, m-1] / (5 * dx)
        A_wz_M1[i, i+2] = 1 / (12 * Re * dx**2) - ux[n, m-1] / (5 * dx)
        A_wz_M1[i, i+3] = 4 * ux[n, m-1] / (105 * dx)
        A_wz_M1[i, i+4] = -ux[n, m-1] / (280 * dx)

    # Fila i=N-4 (n=N-3)
    n = N - 3
    A_wz_M1[N-4, N-7] = -ux[n, m-1] / (60 * dx)
    A_wz_M1[N-4, N-6] = 1 / (12 * Re * dx**2) + 3 * ux[n, m-1] / (20 * dx)
    A_wz_M1[N-4, N-5] = -4 / (3 * Re * dx**2) - 3 * ux[n, m-1] / (4 * dx)
    A_wz_M1[N-4, N-4] = 5 / (2 * Re * dx**2) + 2 / dy**2
    A_wz_M1[N-4, N-3] = -4 / (3 * Re * dx**2) + 3 * ux[n, m-1] / (4 * dx)
    A_wz_M1[N-4, N-2] = 1 / (12 * Re * dx**2) - 3 * ux[n, m-1] / (20 * dx)
    A_wz_M1[N-4, N-1] = ux[n, m-1] / (60 * dx)

    # Fila i=N-3 (n=N-2)
    n = N - 2
    A_wz_M1[N-3, N-5] = 1 / (12 * Re * dx**2) + ux[n, m-1] / (12 * dx)
    A_wz_M1[N-3, N-4] = -4 / (3 * Re * dx**2) - 2 * ux[n, m-1] / (3 * dx)
    A_wz_M1[N-3, N-3] = 5 / (2 * Re * dx**2) + 2 / dy**2
    A_wz_M1[N-3, N-2] = -4 / (3 * Re * dx**2) + 2 * ux[n, m-1] / (3 * dx)
    A_wz_M1[N-3, N-1] = 1 / (12 * Re * dx**2) - ux[n, m-1] / (12 * dx)

    # Fila i=N-2 (n=N-1)
    n = N - 1
    A_wz_M1[N-2, N-4] = 1 / (11 * Re * dx**2) + 5 * ux[n, m-1] / (66 * dx)
    A_wz_M1[N-2, N-3] = -15 / (11 * Re * dx**2) - 7 * ux[n, m-1] / (11 * dx)
    A_wz_M1[N-2, N-2] = 27 / (11 * Re * dx**2) + 2 / dy**2 + ux[n, m-1] / (22 * dx)
    A_wz_M1[N-2, N-1] = -(13 + dx**2) / (11 * Re * dx**2) + (34 + 6 * dx**2) * ux[n, m-1] / (66 * dx)

    # Fila i=N-1 (n=N)
    n = N
    A_wz_M1[N-1, N-4] = -2 * ux[n, m-1] / (33 * dx)
    A_wz_M1[N-1, N-3] = 9 * ux[n, m-1] / (22 * dx)
    A_wz_M1[N-1, N-2] = -18 * ux[n, m-1] / (11 * dx)
    A_wz_M1[N-1, N-1] = 2 / Re + 2 / dy**2 + (85 - 18 * dx**2) * ux[n, m-1] / (66 * dx)


    # ====================================================================
    # 2. ENSAMBLE DEL VECTOR B_wz_M1
    # ====================================================================
    
    # Términos generales en Y (Diferencia central de 2do orden. Se repite para todo n)
    for i in prange(N):
        n = i + 1
        B_wz_M1[i] = (
            + wz[n, m-2] / dy**2 
            + wz[n, m] / dy**2 
            - uy[n, m-1] * (-wz[n, m-2] + wz[n, m]) / (2 * dy)
        )

    # Sumamos las asimetrías de la frontera izquierda en X (n=0)
    # Afecta a los primeros 4 nodos
    B_wz_M1[0] -= -wz[0, m-1] / (Re * dx**2) - (ux[1, m-1] * wz[0, m-1]) / (2 * dx)
    B_wz_M1[1] -= wz[0, m-1] / (12 * Re * dx**2) + (ux[2, m-1] * wz[0, m-1]) / (12 * dx)
    B_wz_M1[2] -= -(ux[3, m-1] * wz[0, m-1]) / (60 * dx)
    B_wz_M1[3] -= (ux[4, m-1] * wz[0, m-1]) / (280 * dx)

    return A_wz_M1, B_wz_M1
@njit(parallel=True)
def construir_matrices_ux_M1(N, m, Re, dx, dy, alpha, gamma, kappa, ux, wz):
    # m corresponde al nivel M_max - 1
    A_ux_M1 = np.zeros((N, N))
    B_ux_M1 = np.zeros(N)

    # ====================================================================
    # 1. ENSAMBLE DE LA MATRIZ A_ux_M1 (Sin 'for' en las fronteras)
    # ====================================================================
    
    # Fila i=0 (n=1)
    A_ux_M1[0, 0] = -(2 / (Re * dx**2)) - 2 / dy**2
    A_ux_M1[0, 1] = 1 / (Re * dx**2)

    # Fila i=1 (n=2)
    A_ux_M1[1, 0] = 4 / (3 * Re * dx**2)
    A_ux_M1[1, 1] = -(5 / (2 * Re * dx**2)) - 2 / dy**2
    A_ux_M1[1, 2] = 4 / (3 * Re * dx**2)
    A_ux_M1[1, 3] = -(1 / (12 * Re * dx**2))

    # Filas centrales (Patrón repetitivo de 5 puntos pentadiagonal)
    for i in prange(2, N - 2):
        A_ux_M1[i, i-2] = -(1 / (12 * Re * dx**2))
        A_ux_M1[i, i-1] = 4 / (3 * Re * dx**2)
        A_ux_M1[i, i]   = -(5 / (2 * Re * dx**2)) - 2 / dy**2
        A_ux_M1[i, i+1] = 4 / (3 * Re * dx**2)
        A_ux_M1[i, i+2] = -(1 / (12 * Re * dx**2))

    # Fila i=N-2 (n=N-1)
    A_ux_M1[N-2, N-4] = -(1 / (11 * Re * dx**2))
    A_ux_M1[N-2, N-3] = 15 / (11 * Re * dx**2)
    A_ux_M1[N-2, N-2] = -(27 / (11 * Re * dx**2)) - 2 / dy**2
    A_ux_M1[N-2, N-1] = (13 + alpha**2 * dx**2) / (11 * Re * dx**2)

    # Fila i=N-1 (n=N)
    A_ux_M1[N-1, N-1] = -(2 / dy**2) + (-alpha**2 - gamma**2 * kappa**2) / Re


    # ====================================================================
    # 2. ENSAMBLE DEL VECTOR B_ux_M1
    # ====================================================================
    
    # Términos generales (Diferencia central de 2do orden. Se repite para todo n)
    for i in prange(N):
        n = i + 1
        B_ux_M1[i] = (
            + ux[n, m-2] / dy**2 
            + ux[n, m] / dy**2 
            + (-wz[n, m-2] + wz[n, m]) / (2 * dy)
        )

    # Sumamos las asimetrías de la frontera izquierda en X (n=0)
    # Afecta a los dos primeros nodos. ¡Ojo con los signos invertidos!
    B_ux_M1[0] -= -ux[0, m-1] / (Re * dx**2)
    B_ux_M1[1] -=  ux[0, m-1] / (12 * Re * dx**2)

    return A_ux_M1, B_ux_M1
@njit(parallel=True)
def construir_matrices_uy_M1(N, m, Re, dx, dy, alpha, gamma, kappa, uy, wz):
    # m corresponde al nivel M_max - 1
    A_uy_M1 = np.zeros((N, N))
    B_uy_M1 = np.zeros(N)

    # ====================================================================
    # 1. ENSAMBLE DE LA MATRIZ A_uy_M1 (Idéntica a A_ux_M1)
    # ====================================================================
    
    # Fila i=0 (n=1)
    A_uy_M1[0, 0] = -(2 / (Re * dx**2)) - 2 / dy**2
    A_uy_M1[0, 1] = 1 / (Re * dx**2)

    # Fila i=1 (n=2)
    A_uy_M1[1, 0] = 4 / (3 * Re * dx**2)
    A_uy_M1[1, 1] = -(5 / (2 * Re * dx**2)) - 2 / dy**2
    A_uy_M1[1, 2] = 4 / (3 * Re * dx**2)
    A_uy_M1[1, 3] = -(1 / (12 * Re * dx**2))

    # Filas centrales (Patrón repetitivo de 5 puntos pentadiagonal)
    for i in prange(2, N - 2):
        A_uy_M1[i, i-2] = -(1 / (12 * Re * dx**2))
        A_uy_M1[i, i-1] = 4 / (3 * Re * dx**2)
        A_uy_M1[i, i]   = -(5 / (2 * Re * dx**2)) - 2 / dy**2
        A_uy_M1[i, i+1] = 4 / (3 * Re * dx**2)
        A_uy_M1[i, i+2] = -(1 / (12 * Re * dx**2))

    # Fila i=N-2 (n=N-1)
    A_uy_M1[N-2, N-4] = -(1 / (11 * Re * dx**2))
    A_uy_M1[N-2, N-3] = 15 / (11 * Re * dx**2)
    A_uy_M1[N-2, N-2] = -(27 / (11 * Re * dx**2)) - 2 / dy**2
    A_uy_M1[N-2, N-1] = (13 + alpha**2 * dx**2) / (11 * Re * dx**2)

    # Fila i=N-1 (n=N)
    A_uy_M1[N-1, N-1] = -(2 / dy**2) + (-alpha**2 - gamma**2 * kappa**2) / Re


    # ====================================================================
    # 2. ENSAMBLE DEL VECTOR B_uy_M1 (Sin condicionales if-elif)
    # ====================================================================
    
    # A) Términos en Y (Se repiten idéntico para todos los nodos n)
    for i in prange(N):
        n = i + 1
        B_uy_M1[i] = -uy[n, m-2] / dy**2 - uy[n, m] / dy**2

    # B) Sumamos asimetrías de la frontera IZQUIERDA (x=0) y sus derivadas de wz
    # i=0 (n=1)
    
    B_uy_M1[0] -= uy[0, m-1] / (Re * dx**2) - (-wz[0, m-1] + wz[2, m-1]) / (2 * dx)
    
    # i=1 (n=2)

    B_uy_M1[1] -= -uy[0, m-1] / (12 * Re * dx**2) - (wz[0, m-1] - 8*wz[1, m-1] + 8*wz[3, m-1] - wz[4, m-1]) / (12 * dx)
    
    # i=2 (n=3)
    B_uy_M1[2] -= -(-wz[0, m-1] + 9*wz[1, m-1] - 45*wz[2, m-1] + 45*wz[4, m-1] - 9*wz[5, m-1] + wz[6, m-1]) / (60 * dx)


    # C) Términos CENTRALES de la derivada de wz en X (Patrón que se repite)
    for i in prange(3, N - 4):
        n = i + 1
        B_uy_M1[i] -= -(3*wz[n-4, m-1] - 32*wz[n-3, m-1] + 168*wz[n-2, m-1] - 672*wz[n-1, m-1] + 
                        672*wz[n+1, m-1] - 168*wz[n+2, m-1] + 32*wz[n+3, m-1] - 3*wz[n+4, m-1]) / (840 * dx)


    # D) Sumamos asimetrías de la frontera DERECHA (x=L) y sus derivadas de wz
    # i=N-4 (n=N-3)
    B_uy_M1[N-4] -= -(-wz[N-6, m-1] + 9*wz[N-5, m-1] - 45*wz[N-4, m-1] + 45*wz[N-2, m-1] - 9*wz[N-1, m-1] + wz[N, m-1]) / (60 * dx)
    
    # i=N-3 (n=N-2)
    B_uy_M1[N-3] -= -(wz[N-4, m-1] - 8*wz[N-3, m-1] + 8*wz[N-1, m-1] - wz[N, m-1]) / (12 * dx)
    
    # i=N-2 (n=N-1)
    B_uy_M1[N-2] -= -(5*wz[N-3, m-1] - 42*wz[N-2, m-1] + 3*wz[N-1, m-1] + (34 + 6*alpha**2 * dx**2)*wz[N, m-1]) / (66 * dx)
    
    # i=N-1 (n=N)
    
    B_uy_M1[N-1] -= -(-4*wz[N-3, m-1] + 27*wz[N-2, m-1] - 108*wz[N-1, m-1] + (85 - 18*alpha**2 * dx**2)*wz[N, m-1]) / (66 * dx)

    return A_uy_M1, B_uy_M1
# ==========================================

# 2. GENERACIÓN DEL INLET DE BLASIUS
# ==========================================
# Llamas a tu función (asegúrate de que devuelva los arreglos)
ux_B, uy_B, wz_B = generar_inlet_blasius(M, dy, U_inf, nu, x0, plot=False)

# ==========================================
# 3. GUARDADO DEL PERFIL DE BLASIUS EN LAS MATRICES 
ux[0, :] = ux_B
uy[0, :] = uy_B
wz[0, :] = wz_B
# 1. Condiciones de free-stream
ux[:, M] = 1
wz[:, M] = 0
uy[:, M] = uy_B[M]
uy[:, 0] = 0
ux[:, 0] = 0
# ====================================================================
# EL MOTOR DE SIMULACIÓN (CICLO EXTERNO)
# ====================================================================
print("Iniciando simulación...")
try:
# Asumimos que max_iter, tolerancia, ux, uy, wz ya existen
    for iteracion in range(max_iter):
        
        # 1. Guardamos el estado anterior para medir el error de convergencia
        ux_old = np.copy(ux)
        uy_old = np.copy(uy)
        wz_old = np.copy(wz)
        
        # ----------------------------------------------------------------
        # BARRIDO ESPACIAL LÍNEA POR LÍNEA (CICLO INTERNO)
        # ----------------------------------------------------------------
        A_ux, B_ux = construir_matrices_wz_m0(N, dx, dy, uy, wz)
        wz[1:N+1,0]= np.linalg.solve(A_ux, B_ux)
        # A) Nivel m = 1

        m1 = 1
        A_ux, B_ux = construir_matrices_wz_m1(N, dx, dy, Re, ux, uy, wz)
        wz[1:N+1,m1]= np.linalg.solve(A_ux, B_ux)

        A_ux, B_ux = construir_matrices_ux_m1(N, Re, dx, dy, alpha, gamma, kappa, ux, wz)
        ux[1:N+1, m1] = np.linalg.solve(A_ux, B_ux)
        
        A_uy, B_uy = construir_matrices_uy_m1(N, Re, dx, dy, alpha, uy, wz, gamma, kappa)
        uy[1:N+1, m1] = np.linalg.solve(A_uy, B_uy)
        
        # (Si tienes la de wz para m=1, agrégala aquí)
        
        # B) Niveles Generales: 2 <= m < M-1
        for m in range(2, M - 1):
            A_wz, B_wz = construir_matrices_wz_mg(N, m, Re, dx, dy, ux, uy, wz)
            wz[1:N+1, m] = np.linalg.solve(A_wz, B_wz)
            A_ux, B_ux = construir_matrices_ux_mg(N, m, Re, dx, dy, alpha, gamma, kappa, ux, wz)
            ux[1:N+1, m] = np.linalg.solve(A_ux, B_ux)
            
            A_uy, B_uy = construir_matrices_uy_mg(N, m, Re, dx, dy, alpha, gamma, kappa, uy, wz)
            uy[1:N+1, m] = np.linalg.solve(A_uy, B_uy)
            
            
        # C) Nivel M - 1
        mM1 = M 
        A_wz, B_wz = construir_matrices_wz_M1(N, mM1, Re, dx, dy, ux, uy, wz)
        wz[1:N+1, mM1-1] = np.linalg.solve(A_wz, B_wz)

        A_ux, B_ux = construir_matrices_ux_M1(N, mM1, Re, dx, dy, alpha, gamma, kappa, ux, wz)
        ux[1:N+1, mM1-1] = np.linalg.solve(A_ux, B_ux)
        
        A_uy, B_uy = construir_matrices_uy_M1(N, mM1, Re, dx, dy, alpha, gamma, kappa, uy, wz)
        uy[1:N+1, mM1-1] = np.linalg.solve(A_uy, B_uy)
        
        # D) Nivel M
    
        # ----------------------------------------------------------------
        # COMPROBACIÓN DE CONVERGENCIA
        # ----------------------------------------------------------------
        error_ux = np.max(np.abs(ux - ux_old))
        error_uy = np.max(np.abs(uy - uy_old))
        error_wz = np.max(np.abs(wz - wz_old))
        
        error_maximo = max(error_ux, error_uy, error_wz)
        
        # Imprimimos el progreso cada 10 iteraciones para no saturar la consola
        if iteracion % 10 == 0:
            print(f"Iteración {iteracion:4d} | Error Máximo: {error_maximo:.3e}| Error ux: {error_ux:.3e} | Error uy: {error_uy:.3e} | Error wz: {error_wz:.3e}")
            
        # Si el error cae por debajo de la tolerancia, salimos del bucle
        if error_maximo < tolerancia:
            print(f"\n¡Convergencia alcanzada en la iteración {iteracion}!")
            break

    else:
        # Se ejecuta solo si el bucle termina sin hacer 'break'
        print("\nAdvertencia: Se alcanzó el límite máximo de iteraciones sin converger.")

except KeyboardInterrupt:
    # Esto atrapa el Ctrl+C
    print(f"\n¡Simulación pausada por el usuario en la iteración {iteracion}!")
    print("Manteniendo los datos en memoria y generando gráficas...")

import matplotlib.pyplot as plt
import numpy as np

def graficar_resultados(ux, uy, wz, dx, dy):
    print("Generando gráficas...")
    # Obtener el tamaño de las matrices
    Nx, My = ux.shape
    
    # Crear mallas de coordenadas reales
    x = np.arange(Nx) * dx
    y = np.arange(My) * dy
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    fig, ax = plt.subplots(3, 1, figsize=(10, 12))
    
    # 1. Velocidad Horizontal (ux)
    c1 = ax[0].contourf(X, Y, ux, levels=50, cmap='jet')
    fig.colorbar(c1, ax=ax[0])
    ax[0].set_title('Velocidad Horizontal (ux)')
    ax[0].set_ylabel('y (m)')
    
    # 2. Velocidad Vertical (uy)
    c2 = ax[1].contourf(X, Y, uy, levels=50, cmap='jet')
    fig.colorbar(c2, ax=ax[1])
    ax[1].set_title('Velocidad Vertical (uy)')
    ax[1].set_ylabel('y (m)')
    
    # 3. Vorticidad (wz)
    c3 = ax[2].contourf(X, Y, wz, levels=50, cmap='RdBu_r') 
    fig.colorbar(c3, ax=ax[2])
    ax[2].set_title('Vorticidad (wz)')
    ax[2].set_ylabel('y (m)')
    ax[2].set_xlabel('x (m)')
    
    plt.tight_layout()
    plt.show()
    
graficar_resultados(ux, uy, wz, dx, dy)
