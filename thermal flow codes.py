#!/usr/bin/env python
# coding: utf-8

import numpy
import math
from matplotlib import pyplot, cm
from mpl_toolkits.mplot3d import Axes3D
get_ipython().run_line_magic('matplotlib', 'inline')

nx = 101
ny = 51
nit = 50
dx = 2 / ((nx - 1)*10000)
dy = 2 / ((ny - 1)*10000)
dy = 1 / ((ny - 1)*10000)
x = numpy.linspace(0, 0.0002, nx)
y = numpy.linspace(0, 0.0001, ny)
X, Y = numpy.meshgrid(x, y)

i=0
j=0

nu = 8.9*10**-4 
g = 9.8
F1 = 0
F2 = 0
dt = .0000011
Q = 0 
Kepa = 0.598 
cp = 4186
beta=5*10**-4 
ts = ((74.01-71.03)/(30-10))*10**-3         

u = numpy.zeros((ny, nx))
un = numpy.zeros((ny, nx))

v = numpy.zeros((ny, nx))
vn = numpy.zeros((ny, nx))

p = 1*numpy.ones((ny, nx))
pn = 1*numpy.ones((ny, nx))

r = 1*numpy.ones((ny, nx))
theta = 1*numpy.ones((ny, nx))
ur = numpy.zeros((ny, nx))
utheta = numpy.zeros((ny, nx))

rho = 1000 

T = 300*numpy.ones((ny, nx))
Tn = 300*numpy.ones((ny, nx))
T0 = 300
b = numpy.zeros((ny, nx))
udiff = 1000000
stepcount = 0
nt = 2100  
angle = 0

def build_up_b(rho, dt, dx, dy, u, v):
    b = numpy.zeros_like(u)
    b[1:-1, 1:-1] = (rho * (1 / dt * ((u[1:-1, 2:] - u[1:-1, 0:-2]) / (2 * dx) +
                                      (v[2:, 1:-1] - v[0:-2, 1:-1]) / (2 * dy)) -
                            ((u[1:-1, 2:] - u[1:-1, 0:-2]) / (2 * dx))**2 -
                            2 * ((u[2:, 1:-1] - u[0:-2, 1:-1]) / (2 * dy) *
                                 (v[1:-1, 2:] - v[1:-1, 0:-2]) / (2 * dx))-
                            ((v[2:, 1:-1] - v[0:-2, 1:-1]) / (2 * dy))**2))
    return b

def pressure_poisson_periodic(p, dx, dy, b):
    pn = numpy.empty_like(p)
    
    for q in range(nit):
        pn = p.copy()
        p[1:-1, 1:-1] = (((pn[1:-1, 2:] + pn[1:-1, 0:-2]) * dy**2 +
                          (pn[2:, 1:-1] + pn[0:-2, 1:-1]) * dx**2) /
                         (2 * (dx**2 + dy**2)) -
                         dx**2 * dy**2 / (2 * (dx**2 + dy**2)) * b[1:-1, 1:-1])
        
        p[-1, :] = p[-2, :]
        p[0, :] = p[1, :]
        p[:,-1] = p[:,-2]
        p[:,0] = p[:,1]
    
    return p

for n in range(nt):
    un = u.copy()
    vn = v.copy()
    Tn = T.copy()
   
    b = build_up_b(rho, dt, dx, dy, u, v)
    p = pressure_poisson_periodic(p, dx, dy, b)
                                
    bf2 = rho*beta*(Tn[1:-1, 1:-1]-T0)*g

    p[-1, :] = p[-2, :]
    p[0, :] = p[1, :]
    p[:,-1] = p[:,-2]
    p[:,0] = p[:,1]

    u[1:-1, 1:-1] = (un[1:-1, 1:-1] -
                     un[1:-1, 1:-1] * dt / dx * 
                    (un[1:-1, 1:-1] - un[1:-1, 0:-2]) -
                     vn[1:-1, 1:-1] * dt / dy * 
                    (un[1:-1, 1:-1] - un[0:-2, 1:-1])  -
                      dt / (2 * rho * dx) * 
                    (p[1:-1, 2:] - p[1:-1, 0:-2]) +
                     nu/rho * (dt / dx**2 * 
                    (un[1:-1, 2:] - 2 * un[1:-1, 1:-1] + un[1:-1, 0:-2]) +
                     dt / dy**2 * 
                    (un[2:, 1:-1] - 2 * un[1:-1, 1:-1] + un[0:-2, 1:-1])))

    
    v[1:-1, 1:-1] = (vn[1:-1, 1:-1] -
                     un[1:-1, 1:-1] * dt / dx * 
                    (vn[1:-1, 1:-1] - vn[1:-1, 0:-2]) -
                     vn[1:-1, 1:-1] * dt / dy * 
                    (vn[1:-1, 1:-1] - vn[0:-2, 1:-1])  -
                      dt / (2 * rho * dy) * 
                    (p[2:, 1:-1] - p[0:-2, 1:-1]) +
                     nu/rho * (dt / dx**2 *
                    (vn[1:-1, 2:] - 2 * vn[1:-1, 1:-1] + vn[1:-1, 0:-2]) +
                     dt / dy**2 * 
                    (vn[2:, 1:-1] - 2 * vn[1:-1, 1:-1] + vn[0:-2, 1:-1]))+bf2*dt/rho)
    ts = ((74.01-71.03)/(30-10))*10**-3 
    ts = 1.8/10000 
    
    for i in range(21):
        for j in range(21):
            if i**2+j**2 <= 20**2:
                v[j,i] = 0
                u[j,i] = 0
            if i**2+j**2 >40**2 and i**2+j**2 < 41**2:
                nu = 0.0000721
                dTdy = (T[j, i] - T[j-1, i]) / dy 
                max_dTdy = 0.00026  
                dTdy = numpy.clip(dTdy, -max_dTdy, max_dTdy)
                v[j,i] += -ts / nu * dTdy

    u[1:-1, -1] = 0
    u[1:-1, 0] = 0

    v[1:-1, -1] = 0

    u[0, :] = 0
    u[-1, :] = 0
    v[0, :] = 0
    v[-1, :] = 0
    u[-1, :] = u[-2, :]
    u[0, :] = u[1, :]
    v[:,-1] = v[:,-2]
    v[:,0] = v[:,1]
        
    T[1:-1, 1:-1] = (Tn[1:-1, 1:-1] -
                     un[1:-1, 1:-1] * dt / dx * 
                    (Tn[1:-1, 1:-1] - Tn[1:-1, 0:-2]) -
                     vn[1:-1, 1:-1] * dt / dy * 
                    (Tn[1:-1, 1:-1] - Tn[0:-2, 1:-1]) +
                     Kepa/(rho*cp) * (dt / dx**2 * 
                    (Tn[1:-1, 2:] - 2 * Tn[1:-1, 1:-1] + Tn[1:-1, 0:-2]) +
                     dt / dy**2 * 
                    (Tn[2:, 1:-1] - 2 * Tn[1:-1, 1:-1] + Tn[0:-2, 1:-1])))

    for i in range(21):
        for j in range(21):
            if i**2+j**2 <21**2:
                T[j,i] = 350-2.38*j         
    stepcount += 1

def streamplotting(u, v, p):
    fig = pyplot.figure(figsize=(11, 7), dpi=100)
    pyplot.contourf(X, Y, p, alpha=0.5, cmap=cm.viridis)
    pyplot.colorbar()
    pyplot.contour(X, Y, p, cmap=cm.viridis)
    pyplot.streamplot(X, Y, u, v)
    pyplot.xlabel('X')
    pyplot.ylabel('Y')

fig = pyplot.figure(figsize=(11,7), dpi=160)
levels = numpy.linspace(300,350,100)
pyplot.contourf(X, Y, T, levels=levels, alpha=0.7, cmap=cm.jet)  
cbar = pyplot.colorbar()
pyplot.quiver(X, Y, u, v, headwidth=2, headaxislength=10)
pyplot.gca().set_aspect("equal")