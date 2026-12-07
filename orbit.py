from vpython import sphere, vector, rate, color

# 1. Define physical constants and initial states
G = 1.0
sun = sphere(pos=vector(0, 0, 0), radius=0.4, color=color.yellow, mass=100)
planet = sphere(pos=vector(4, 0, 0), radius=0.15, color=color.cyan, make_trail=True)
planet.vel = vector(0, 4.8, 0)  # Tangential velocity

dt = 0.005

# 2. Integrate Newton's Law of Gravitation step-by-step
while True:
    rate(200)
    r_vec = sun.pos - planet.pos
    dist = r_vec.mag
    force = (G * sun.mass / dist**2) * r_vec.norm()  # F = G*M*m / r^2
    
    planet.vel += force * dt     # Update velocity (a = F/m)
    planet.pos += planet.vel * dt  # Update position