"""
CCS 2226 Foundations of AI - 2026
Task Two: Constraint Satisfaction Program
(a) Colour the five regions of Australia using 3 colours (Blue, Red, Green)
    - No two adjacent regions may share the same colour
(b) Colour Nairobi's 17 sub-counties using the least possible colours
Author: [Kariuki Samuel Wesley Ngigi- CIT-227-114/2024]
"""

from constraint import Problem
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

print("=" * 55)
print("  CCS 2226 - Task 2: Constraint Satisfaction")
print("=" * 55)

# (a) Australia Map Colouring – 3 Colours
print("\n[PART A] Australia Map Colouring")
print("-" * 40)

# Five mainland regions / territories
australia_regions = [
    "Western Australia",
    "Northern Territory",
    "South Australia",
    "Queensland",
    "New South Wales",
    "Victoria"
]

# Adjacency list – regions that share a border
australia_adjacencies = [
    ("Western Australia",  "Northern Territory"),
    ("Western Australia",  "South Australia"),
    ("Northern Territory", "South Australia"),
    ("Northern Territory", "Queensland"),
    ("South Australia",    "Queensland"),
    ("South Australia",    "New South Wales"),
    ("South Australia",    "Victoria"),
    ("Queensland",         "New South Wales"),
    ("New South Wales",    "Victoria"),
]

COLOURS_3 = ["Blue", "Red", "Green"]

# Set up the CSP
aus_problem = Problem()
aus_problem.addVariables(australia_regions, COLOURS_3)

# Constraint: adjacent regions must have different colours
for r1, r2 in australia_adjacencies:
    aus_problem.addConstraint(lambda a, b: a != b, (r1, r2))

solution_aus = aus_problem.getSolution()

print("  Regions and assigned colours:")
for region, colour in solution_aus.items():
    print(f"    {region:<25} → {colour}")

# Verify no adjacent pair shares a colour
violations = [(r1, r2) for r1, r2 in australia_adjacencies
              if solution_aus[r1] == solution_aus[r2]]
print(f"\n  Constraint violations: {len(violations)} (should be 0)")
print("  ✓ Australia colouring solved successfully!" if not violations else "  ✗ Violations found!")

# ── Visualise Australia solution ──
colour_map = {"Blue": "#4A90D9", "Red": "#E74C3C", "Green": "#2ECC71"}

# Approximate centroid positions for labels (lon, lat)
region_positions = {
    "Western Australia":  (0.15, 0.45),
    "Northern Territory": (0.42, 0.72),
    "South Australia":    (0.42, 0.38),
    "Queensland":         (0.68, 0.65),
    "New South Wales":    (0.70, 0.35),
    "Victoria":           (0.62, 0.18),
}

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_facecolor('#D6EAF8')
ax.set_title("CCS 2226 – Task 2(a): Australia Map Colouring\n"
             "No two adjacent regions share the same colour",
             fontsize=12, fontweight='bold')

# Draw each region as a circle with its assigned colour
for region, (x, y) in region_positions.items():
    c = colour_map[solution_aus[region]]
    circle = plt.Circle((x, y), 0.09, color=c, ec='black', linewidth=1.5, zorder=3)
    ax.add_patch(circle)
    # Short label
    short = region.replace("Western ", "W.\n").replace("Northern ", "N.\n")\
                  .replace("South ", "S.\n").replace("Queensland", "QLD")\
                  .replace("New South Wales", "NSW").replace("Victoria", "VIC")
    ax.text(x, y, short, ha='center', va='center', fontsize=7.5,
            fontweight='bold', color='white', zorder=4)

# Draw adjacency lines
for r1, r2 in australia_adjacencies:
    x1, y1 = region_positions[r1]
    x2, y2 = region_positions[r2]
    ax.plot([x1, x2], [y1, y2], 'k-', linewidth=0.8, alpha=0.4, zorder=2)

# Legend
legend_patches = [mpatches.Patch(color=colour_map[c], label=c) for c in COLOURS_3]
ax.legend(handles=legend_patches, loc='lower right', fontsize=10)
ax.axis('off')

plt.tight_layout()
plt.savefig("task2a_australia.png", dpi=130)
plt.close()
print("  Saved: task2a_australia.png")


# (b) Nairobi 17 Sub-Counties – Minimum Colours
print("\n[PART B] Nairobi Sub-County Colouring")
print("-" * 40)

# Nairobi's 17 official sub-counties
nairobi_subcounties = [
    "Westlands", "Dagoretti North", "Dagoretti South", "Langata",
    "Kibra", "Roysambu", "Kasarani", "Ruaraka", "Embakasi South",
    "Embakasi North", "Embakasi Central", "Embakasi East", "Embakasi West",
    "Makadara", "Kamukunji", "Starehe", "Mathare"
]

# Adjacency based on geographic borders of Nairobi sub-counties
nairobi_adjacencies = [
    ("Westlands",        "Roysambu"),
    ("Westlands",        "Dagoretti North"),
    ("Westlands",        "Starehe"),
    ("Dagoretti North",  "Dagoretti South"),
    ("Dagoretti North",  "Westlands"),
    ("Dagoretti North",  "Langata"),
    ("Dagoretti South",  "Dagoretti North"),
    ("Dagoretti South",  "Langata"),
    ("Dagoretti South",  "Kibra"),
    ("Langata",          "Dagoretti North"),
    ("Langata",          "Dagoretti South"),
    ("Langata",          "Kibra"),
    ("Langata",          "Embakasi West"),
    ("Kibra",            "Langata"),
    ("Kibra",            "Dagoretti South"),
    ("Kibra",            "Makadara"),
    ("Kibra",            "Embakasi West"),
    ("Roysambu",         "Westlands"),
    ("Roysambu",         "Kasarani"),
    ("Roysambu",         "Mathare"),
    ("Kasarani",         "Roysambu"),
    ("Kasarani",         "Ruaraka"),
    ("Kasarani",         "Mathare"),
    ("Kasarani",         "Embakasi North"),
    ("Ruaraka",          "Kasarani"),
    ("Ruaraka",          "Embakasi North"),
    ("Ruaraka",          "Makadara"),
    ("Embakasi North",   "Kasarani"),
    ("Embakasi North",   "Ruaraka"),
    ("Embakasi North",   "Embakasi Central"),
    ("Embakasi North",   "Embakasi East"),
    ("Embakasi Central", "Embakasi North"),
    ("Embakasi Central", "Embakasi East"),
    ("Embakasi Central", "Embakasi West"),
    ("Embakasi Central", "Makadara"),
    ("Embakasi East",    "Embakasi North"),
    ("Embakasi East",    "Embakasi Central"),
    ("Embakasi East",    "Embakasi South"),
    ("Embakasi West",    "Embakasi Central"),
    ("Embakasi West",    "Embakasi South"),
    ("Embakasi West",    "Kibra"),
    ("Embakasi West",    "Langata"),
    ("Embakasi South",   "Embakasi East"),
    ("Embakasi South",   "Embakasi West"),
    ("Makadara",         "Ruaraka"),
    ("Makadara",         "Embakasi Central"),
    ("Makadara",         "Kibra"),
    ("Makadara",         "Kamukunji"),
    ("Kamukunji",        "Makadara"),
    ("Kamukunji",        "Starehe"),
    ("Kamukunji",        "Mathare"),
    ("Starehe",          "Westlands"),
    ("Starehe",          "Kamukunji"),
    ("Starehe",          "Mathare"),
    ("Mathare",          "Roysambu"),
    ("Mathare",          "Kasarani"),
    ("Mathare",          "Kamukunji"),
    ("Mathare",          "Starehe"),
]

# Try from 3 colours upward – find the minimum that works
solution_nbi = None
min_colours_needed = None

for num_colours in range(3, 8):
    colours = [f"Colour{i+1}" for i in range(num_colours)]
    nbi_problem = Problem()
    nbi_problem.addVariables(nairobi_subcounties, colours)
    for r1, r2 in nairobi_adjacencies:
        nbi_problem.addConstraint(lambda a, b: a != b, (r1, r2))

    sol = nbi_problem.getSolution()
    if sol:
        solution_nbi = sol
        min_colours_needed = num_colours
        break

print(f"  Minimum colours needed for Nairobi: {min_colours_needed}")
print("\n  Sub-county colour assignments:")
for sc, colour in solution_nbi.items():
    print(f"    {sc:<22} → {colour}")

# Verify
violations_nbi = [(r1, r2) for r1, r2 in nairobi_adjacencies
                  if solution_nbi[r1] == solution_nbi[r2]]
print(f"\n  Constraint violations: {len(violations_nbi)} (should be 0)")
print("  ✓ Nairobi colouring solved successfully!" if not violations_nbi else "  ✗ Violations found!")

# ── Visualise Nairobi solution ──
palette = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12",
           "#9B59B6", "#1ABC9C", "#E67E22"]
colour_labels = {f"Colour{i+1}": palette[i] for i in range(min_colours_needed)}

# Approximate positions for a circular layout
import math
positions = {}
n = len(nairobi_subcounties)
for i, sc in enumerate(nairobi_subcounties):
    angle = 2 * math.pi * i / n
    r = 0.35
    positions[sc] = (0.5 + r * math.cos(angle), 0.5 + r * math.sin(angle))

fig, ax = plt.subplots(figsize=(12, 10))
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_facecolor('#ECF0F1')
ax.set_title(f"CCS 2226 – Task 2(b): Nairobi Sub-County Colouring\n"
             f"Minimum colours needed: {min_colours_needed}",
             fontsize=12, fontweight='bold')

# Draw adjacency lines
for r1, r2 in nairobi_adjacencies:
    x1, y1 = positions[r1]
    x2, y2 = positions[r2]
    ax.plot([x1, x2], [y1, y2], 'gray', linewidth=0.6, alpha=0.4, zorder=1)

# Draw each sub-county
for sc, (x, y) in positions.items():
    c = colour_labels[solution_nbi[sc]]
    circle = plt.Circle((x, y), 0.055, color=c, ec='white',
                         linewidth=1.5, zorder=3)
    ax.add_patch(circle)
    short = sc.replace("Embakasi ", "Emb.\n").replace("Dagoretti ", "Dag.\n")
    ax.text(x, y, short, ha='center', va='center',
            fontsize=6, fontweight='bold', color='white', zorder=4)

# Legend
legend_patches = [mpatches.Patch(color=colour_labels[f"Colour{i+1}"],
                  label=f"Colour {i+1}") for i in range(min_colours_needed)]
ax.legend(handles=legend_patches, loc='lower right', fontsize=10)
ax.axis('off')

plt.tight_layout()
plt.savefig("task2b_nairobi.png", dpi=130)
plt.close()
print("  Saved: task2b_nairobi.png")

print("\n" + "=" * 55)
print("  Task 2 Complete!")
print(f"  Australia coloured with 3 colours ✓")
print(f"  Nairobi coloured with {min_colours_needed} colours ✓")
print("=" * 55)