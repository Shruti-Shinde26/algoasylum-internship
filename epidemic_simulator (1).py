# Epidemic Simulator
# I built this step by step - started with just movement, then added infection logic

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

N = 100            # number of people
INFECTED_START = 5 # how many start infected
BOX_SIZE = 10.0
MOVE_SPEED = 0.15
INFECTION_RADIUS = 0.6
INFECTION_PROB = 0.3   # 30% chance of catching it on contact
RECOVERY_TIME = 80     # ticks before recovery/death
DEATH_PROB = 0.1       # 10% chance of dying vs recovering
TICKS = 300

# states
S = 0  # susceptible
I = 1  # infected
R = 2  # recovered
D = 3  # dead

np.random.seed(42)

# initialise people - random positions, everyone susceptible at first
positions = np.random.uniform(0, BOX_SIZE, (N, 2))
states = np.array([S] * N)
infected_timer = np.zeros(N)  # how long each person has been infected

# infect a few people at the start
start_infected = np.random.choice(N, INFECTED_START, replace=False)
states[start_infected] = I

# track counts over time
history = {"S": [], "I": [], "R": [], "D": []}

def count_states():
    return {
        "S": np.sum(states == S),
        "I": np.sum(states == I),
        "R": np.sum(states == R),
        "D": np.sum(states == D),
    }

# --- main simulation loop ---
for tick in range(TICKS):
    # 1. move everyone randomly (dead people don't move)
    alive = states != D
    move = np.random.uniform(-MOVE_SPEED, MOVE_SPEED, (N, 2))
    positions[alive] += move[alive]

    # keep inside the box (bounce off walls)
    positions = np.clip(positions, 0, BOX_SIZE)

    # 2. check contacts - who is close to an infected person?
    infected_idx = np.where(states == I)[0]
    susceptible_idx = np.where(states == S)[0]

    for inf in infected_idx:
        for sus in susceptible_idx:
            dist = np.linalg.norm(positions[inf] - positions[sus])
            if dist < INFECTION_RADIUS:
                if np.random.random() < INFECTION_PROB:
                    states[sus] = I
                    infected_timer[sus] = 0

    # 3. update infection timers
    for i in range(N):
        if states[i] == I:
            infected_timer[i] += 1
            if infected_timer[i] >= RECOVERY_TIME:
                if np.random.random() < DEATH_PROB:
                    states[i] = D
                else:
                    states[i] = R

    # record counts
    c = count_states()
    for key in history:
        history[key].append(c[key])

# --- plot results ---
ticks = list(range(TICKS))

plt.figure(figsize=(10, 5))
plt.plot(ticks, history["S"], label="Susceptible", color="steelblue")
plt.plot(ticks, history["I"], label="Infected", color="red")
plt.plot(ticks, history["R"], label="Recovered", color="green")
plt.plot(ticks, history["D"], label="Dead", color="gray")
plt.xlabel("Time (ticks)")
plt.ylabel("Number of people")
plt.title("Epidemic Simulation")
plt.legend()
plt.tight_layout()
plt.savefig("epidemic_result.png", dpi=100)
plt.show()

print(f"Final state: S={history['S'][-1]}, I={history['I'][-1]}, R={history['R'][-1]}, D={history['D'][-1]}")
print("Plot saved.")

# --- what determines runtime? ---
# the inner loop is O(infected * susceptible) which is at worst O(n^2)
# to improve: use a spatial grid - divide box into cells, only check nearby cells
# for 100 people it's fine, but for 10000 it would be slow
# another option: scipy.spatial.cKDTree for fast radius queries
