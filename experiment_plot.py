#Code by Amelia Spadaccini 04/29/2026
#Adapted from Joel Johnson's code via Claude

import matplotlib.pyplot as plt #must use to achieve desired styling
import matplotlib.animation as animation #not necessary for the static plot, but can be used in terms of plotting according to time
import matplotlib.colors as mcolors #for custom colormap based on Fresnel zone radius
import pandas as pd #for reading CSV data and handling it in a structured way
import numpy as np #for numerical operations, especially for Fresnel zone calculations and array manipulations

# ── Read CSV data ─────────────────────────────────────────────────────────────
ResearchData = pd.read_csv('001_parsed.csv', header=None) #used to read file, file name can be changed according to file
theta_data = ResearchData.iloc[:, 5].values   # col 5 = azimuth
r_data     = ResearchData.iloc[:, 2].values   # col 2 = RH

# ── Filter to azimuth sector ──────────────────────────────────────────────────
min_deg = 200 #sector can be changed according to desired range, but should be between 0 and 360
max_deg = 325 #sector can be changed according to desired range, but should be between 0 and 360
mask = (theta_data >= min_deg) & (theta_data <= max_deg) #boolean mask to filter data points within the specified azimuth range
theta_filtered = theta_data[mask] #filtered azimuth values that fall within the specified sector
r_filtered     = r_data[mask] #filtered RH values corresponding to the filtered azimuth values

angular_range = max_deg - min_deg + 1 #total number of degrees in the specified sector, used for defining the angular resolution of the plot
n_r_bins      = 10 #number of radial bins for the plot, can be adjusted based on desired resolution and range of RH values

# ── Fresnel zone functions ────────────────────────────────────────────────────
c = 3e8 # speed of light in m/s
freq_map = {
    1:   1575.42e6,
    20:  1227.60e6,
    5:   1176.45e6,
    101: 1602.00e6,
    102: 1246.00e6,
    201: 1575.42e6,
    205: 1176.45e6,
    206: 1207.14e6,
    207: 1191.79e6,
    208: 1278.75e6,
} #mapping of frequency codes to their corresponding frequencies in Hz, used for calculating the Fresnel zone radius based on the signal frequency

def fresnel_radius_gnssr(n, freq_code, RH, elev_deg): #function to calculate the Fresnel zone radius for GNSS-R observations, where n is the zone number (1 for the first Fresnel zone), freq_code is the code representing the signal frequency, RH is the range height, and elev_deg is the elevation angle in degrees
    freq_hz    = freq_map.get(freq_code, 1575.42e6) #get the frequency in Hz based on the provided frequency code, defaulting to L1 frequency if the code is not found in the mapping
    wavelength = c / freq_hz #calculate the wavelength of the signal based on the speed of light and the frequency
    e          = np.radians(elev_deg) #convert the elevation angle from degrees to radians for use in the Fresnel zone radius calculation
    return np.sqrt(n * wavelength * RH / np.sin(e)) #return the calculated Fresnel zone radius based on the formula for GNSS-R observations, which takes into account the zone number, wavelength, range height, and elevation angle

# ── Parse rows using pandas (comma-separated, no header) ─────────────────────
nuuk_rows = [] #list to store parsed rows from the CSV file, where each row is represented as a dictionary containing the relevant parameters (RH, frequency code, elevation angles, and azimuth) for each observation
for _, row in ResearchData.iterrows(): #iterate over each row in the DataFrame, using iterrows() to access the index and row data, and attempt to parse the relevant parameters while handling potential errors (such as missing or malformed data) using a try-except block
    try:
        nuuk_rows.append({ #append a dictionary to the nuuk_rows list for each valid row, containing the parsed parameters needed for the Fresnel zone calculations and plotting
            "RH":   float(row[2]), #parse the range height (RH) from column 2 and convert it to a float, which represents the distance from the observer to the reflecting surface in meters
            "freq": int(row[10]), #parse the frequency code from column 10 and convert it to an integer, which will be used to determine the signal frequency for the Fresnel zone calculations
            "emin": float(row[7]), #parse the minimum elevation angle from column 7 and convert it to a float, which represents the lowest elevation angle at which the signal was observed in degrees
            "emax": float(row[8]), #parse the maximum elevation angle from column 8 and convert it to a float, which represents the highest elevation angle at which the signal was observed in degrees
            "azim": float(row[5]), #parse the azimuth angle from column 5 and convert it to a float, which represents the direction of the observation in degrees, used for filtering and plotting in the polar diagram
        })
    except (ValueError, IndexError): #handle potential errors that may arise during parsing, such as ValueError if the conversion to float or int fails due to invalid data, or IndexError if the expected columns are not present in the row; in such cases, the row is skipped and the loop
        continue

# ── Compute Fresnel radii for all observations ────────────────────────────────
all_radii = [ #list comprehension to compute the Fresnel zone 1 radius for each observation in the nuuk_rows list, using the fresnel_radius_gnssr function and passing the relevant parameters (frequency code, range height, and average elevation angle) for each observation
    fresnel_radius_gnssr(1, r["freq"], r["RH"], (r["emin"] + r["emax"]) / 2) #calculate the Fresnel zone 1 radius for each observation by taking the average of the minimum and maximum elevation angles, which provides a representative elevation angle for the observation, and using the frequency code and range height to determine the appropriate wavelength and distance for the calculation
    for r in nuuk_rows #iterate over each parsed row in the nuuk_rows list and apply the Fresnel zone radius calculation to generate a list of Fresnel zone 1 radii for all valid observations, which will be used for color-coding the polar diagram based on the range of Fresnel zone sizes observed in the data
]

if len(all_radii) == 0: #check if any valid rows were parsed and if the all_radii list is empty, which would indicate that no valid observations were found in the CSV file; if this is the case, raise a ValueError to alert the user that no data was parsed and to check the contents of the CSV file for potential issues (such as incorrect formatting, missing values, or invalid data types)
    raise ValueError("No rows parsed — check your CSV file.") 

# Sector-filtered stats for ring overlay
sector_rows = [r for r in nuuk_rows if min_deg <= r["azim"] <= max_deg] #filter the parsed rows to include only those observations that fall within the specified azimuth sector (between min_deg and max_deg), which will be used to calculate the mean range height (RH) and mean Fresnel zone radius for the observations in that sector, providing context for the ring overlays in the polar diagram
if sector_rows: #check if there are any valid observations in the specified azimuth sector; if there are, calculate the mean range height (RH) and mean Fresnel zone 1 radius for those observations to provide context for the ring overlays in the polar diagram, which will help visualize the typical Fresnel zone size and range height for the observations in that sector; if there are no valid observations in the sector, default values for mean RH and mean Fresnel zone radius are assigned to ensure that the plot can still be generated without errors
    mean_RH      = np.mean([r["RH"] for r in sector_rows]) #calculate the mean range height (RH) for the observations in the specified azimuth sector by taking the average of the RH values from the filtered rows, which provides a representative range height for the observations in that sector and can be used to contextualize the Fresnel zone sizes in the plot
    mean_fresnel = np.mean([ #calculate the mean Fresnel zone 1 radius for the observations in the specified azimuth sector by taking the average of the Fresnel zone 1 radii calculated for each observation in that sector, which provides a representative Fresnel zone size for the observations in that sector and can be used to contextualize the ring overlays in the polar diagram
        fresnel_radius_gnssr(1, r["freq"], r["RH"], (r["emin"] + r["emax"]) / 2) #calculate the Fresnel zone 1 radius for each observation in the sector by applying the fresnel_radius_gnssr function to the relevant parameters (frequency code, range height, and average elevation angle) for each observation, and then take the average of those radii to get the mean Fresnel zone radius for the sector
        for r in sector_rows #iterate over each filtered row in the sector_rows list and apply the Fresnel zone radius calculation to generate a list of Fresnel zone 1 radii for the observations in that sector, which will be used to calculate the mean Fresnel zone radius and provide context for the ring overlays in the polar diagram
    ])
else:
    mean_RH      = 15.0 #default mean range height (RH) in meters
    mean_fresnel = 5.0 #default mean fresnel zone 1 radius in meters

# ── Colormap based on Fresnel zone 1 radius range ────────────────────────────
r_fresnel_min = np.floor(np.min(all_radii)) #calculate the minimum Fresnel zone 1 radius from the list of all calculated radii and round it down to the nearest whole number using np.floor, which will be used as the lower boundary for the color-coding in the polar diagram, allowing for a clear distinction between different ranges of Fresnel zone sizes observed in the data
r_fresnel_max = np.ceil(np.max(all_radii)) #calculate the maximum Fresnel zone 1 radius from the list of all calculated radii and round it up to the nearest whole number using np.ceil, which will be used as the upper boundary for the color-coding in the polar diagram, ensuring that all observed Fresnel zone sizes are included within the defined color range for visual representation in the plot
n_zones       = 6 #number of discrete color zones to represent different ranges of Fresnel zone 1 radii in the polar diagram, which can be adjusted based on the desired level of granularity in the color-coding; a higher number of zones will provide a more detailed color gradient, while a lower number will create broader categories for the Fresnel zone sizes

boundaries = np.linspace(r_fresnel_min, r_fresnel_max, n_zones + 1) #calculate the boundaries for the color zones by creating a linearly spaced array of values between the minimum and maximum Fresnel zone 1 radii, with n_zones + 1 total values to define the edges of each color zone; these boundaries will be used to determine which color corresponds to each range of Fresnel zone sizes in the polar diagram, allowing for a clear visual distinction between different ranges of Fresnel zone radii observed in the data
colors     = ["#1973DB", "#4CAF50", "#FFEB3B", "#FF9800", "#F44336", "#9C27B0"] #list of the hex color codes according to the Fresnel zone 1 radius range, where each color corresponds to a specific range of Fresnel zone sizes defined by the boundaries; these colors will be used in the colormap for the polar diagram to visually differentiate between observations with different Fresnel zone radii
cmap = mcolors.ListedColormap(colors) #creates a colormap using the above specificed list of colors
cmap.set_bad(color='none') #set the color for any data points that fall outside the defined boundaries (i.e., those that are considered "bad" or invalid) to 'none', which means they will not be displayed in the plot, ensuring that only valid observations with Fresnel zone radii within the specified range are visually represented in the polar diagram
norm = mcolors.BoundaryNorm(boundaries, ncolors=n_zones) #creates a normalization object that maps the Fresnel zone 1 radius values to the corresponding color zones defined by the boundaries and the number of zones; this normalization will be used when plotting the data in the polar diagram to ensure that each observation is colored according to its Fresnel zone radius based on the defined color scheme, allowing for a clear visual representation of the distribution of Fresnel zone sizes in the data

# ── Figure / axes ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(subplot_kw=dict(projection='polar'), facecolor='white') #creates a figure with a white background and a polar subplot
fig.patch.set_facecolor('white') #set the face color of the figure to white
ax.set_facecolor("#000000") #set the face color of the POLAR axes to black
ax.set_theta_zero_location('N') #sets the zero location of the theta axis to 'N' or North, meant to mirror a compass more closely
ax.set_thetamin(min_deg) #set min angle of the theta axis to min_deg, which defines the starting point of the angular range for the polar diagram, ensuring that the plot focuses on the specified sector of interest (between min_deg and max_deg)
ax.set_thetamax(max_deg) #set max angle of the theta axis to max_deg, which defines the ending point of the angular range for the polar diagram, ensuring that the plot focuses on the specified sector of interest (between min_deg and max_deg)
ax.set_theta_direction(-1) #sets the direction of increasing theta to be clockwise rather than counterclockwise to ensure no confusion in interpretation
for spine in ax.spines.values(): #set the edge color of the spines to white, creating a clear boundary between the plot and the background
    spine.set_edgecolor('white') 
ax.set_rlabel_position(67.5) #sets the radial label position
ax.tick_params(axis='y', pad=10) #adjusts the padding of the radial ticks to prevent overlap with the tick labels

r_max_m = 500 #sets the maximum range to height in meters
n_rings  = 9 #number of concentric rings to represent different ranges of the values in the diagram
tick_positions  = np.linspace(0, n_r_bins - 1, n_rings) #calculate the positions of the radial ticks based on the number of radial bins and the desired number of rings, which will be used to place the tick marks on the radial axis of the polar diagram at regular intervals corresponding to the defined radial bins
tick_labels_m  = np.linspace(0, r_max_m, n_rings) #create the tick labels for the radial ticks in meters
ax.set_yticks(tick_positions) #sets the position of the previously calculated tick positions on the radial axis of the polar diagram
ax.set_yticklabels([f"{v:.2f}" for v in tick_labels_m], color='gray', fontsize=8) #sets the labels for the radial ticks
ax.tick_params(axis='y', labelcolor='gray', labelsize=8, colors='gray', direction='in', length=6) #adjust the appearance of the radial ticks
ax.tick_params(axis='x', labelcolor='black', labelsize=9, colors='gray', direction='in', length=6) #adjust the appearance of the angular ticks
ax.set_ylim(0, n_r_bins - 1) #set the limits of the radial axis to ensure that the plot focuses on the defined range of RH values corresponding to the radial bins

# ── pcolormesh grid ───────────────────────────────────────────────────────────
theta_edges = np.linspace(min_deg, max_deg + 1, angular_range + 1) #calculate the edges of the theta bins for the pcolormesh grid by creating a linearly spaced array of values from min_deg to max_deg + 1, with a total of angular_range + 1 values to define the edges of each angular bin; these edges will be used to create the grid for the polar diagram, allowing for the correct placement of data points based on their azimuth values within the specified sector
rad_edges   = np.arange(n_r_bins + 1) #calculate the edges of the radial bins for the pcolormesh grid by creating an array of values from 0 to n_r_bins (inclusive) using np.arange, which will define the edges of each radial bin in the polar diagram, allowing for the correct placement of data points based on their RH values within the defined range of radial bins
theta_mesh, rad_mesh = np.meshgrid(np.deg2rad(theta_edges), rad_edges) #create a meshgrid for the theta and radial edges, converting the theta edges from degrees to radians using np.deg2rad, which will be used to create the grid for the pcolormesh plot in the polar diagram, allowing for the correct mapping of data points based on their azimuth and RH values within the specified sector and radial range

scan = np.full((angular_range, n_r_bins), np.nan) #initialize a 2D array to hold the Fresnel zone radius values for each combination of theta and radial bins, filled with NaN values to indicate that they are initially empty; this array will be updated with the calculated Fresnel zone radii for each observation based on their azimuth and RH values, allowing for the creation of the pcolormesh plot in the polar diagram where each cell corresponds to a specific range of azimuth and RH values and is colored according to the Fresnel zone radius
pc = ax.pcolormesh( 
    theta_mesh, rad_mesh, scan.T,
    cmap=cmap, norm=norm,
    shading='flat'
) 
"create a pcolormesh plot on the polar axes using the theta and radial meshgrids, "
"with the scan array transposed to match the shape of the meshgrids; the colormap and normalization defined earlier are applied to color-code the cells based on the Fresnel zone radius values, "
"and shading is set to 'flat' for a clear representation of each cell's color without interpolation, "
"allowing for a visual representation of the distribution of Fresnel zone sizes across different azimuth and RH values in the specified sector"

# ── Fresnel ring overlays ─────────────────────────────────────────────────────
r_min_data = 10 #minimum RH value to consider for the plot
r_max_data = r_min_data + n_r_bins #maximum RH value to consider for the plot

def rh_to_bin(rh_m):
    return rh_m - r_min_data
#function to convert a given RH value in meters to the corresponding radial bin index for the plot, where rh_m is the range height in meters; this function subtracts the minimum RH value considered for the plot (r_min_data) from the given RH value to determine which radial bin it falls into, allowing for the correct placement of data points on the radial axis of the polar diagram based on their RH values
theta_arc         = np.linspace(np.deg2rad(min_deg), np.deg2rad(max_deg), 300) #create an array of theta values that form a continuous arc from min_deg to max_deg, converted to radians
fresnel_bin       = rh_to_bin(mean_RH) #convert the mean range height (RH) to the corresponding radial bin index using the rh_to_bin function dashed line representing the mean RH on the plot
bin_scale         = (n_r_bins - 1) / (r_max_m * 1000) #scale factor to convert from meters to radial bin indices, calculated based on the total number of radial bins and the maximum RH value in meters (converted from kilometers), which will be used to determine the width of the Fresnel zone ring overlays in terms of radial bins on the plot
fresnel_bin_width = mean_fresnel * bin_scale #calculate the width of the Fresnel zone ring overlays in terms of radial bins by multiplying the mean Fresnel zone radius (in meters) by the bin scale factor, which converts the physical size of the Fresnel zone into the corresponding number of radial bins on the plot

inner_bin = max(0,            fresnel_bin - fresnel_bin_width) #calculates the inner boundary of the Fresnel zone ring overlay
outer_bin = min(n_r_bins - 1, fresnel_bin + fresnel_bin_width) #calculates the outer boundary of the Fresnel zone ring overlay

ax.plot(theta_arc, np.full_like(theta_arc, fresnel_bin), #plot a dashed line representing the mean RH on the plot
        color='cyan', lw=1.5, ls='--', label=f'Mean RH ({mean_RH:.1f} m)') #plot a dashed line at the radial position corresponding to the mean RH value
ax.plot(theta_arc, np.full_like(theta_arc, inner_bin), #plot a dotted line representing the inner boundary of the fresnel zone ring overlay
        color='white', lw=1.0, ls=':', alpha=0.6) #plot a dotted line at the radial position corresponding to the inner boundary of the fresnel zone ring overlay
ax.plot(theta_arc, np.full_like(theta_arc, outer_bin), #plot a dotted line representing the outer boundary of the fresnel zone ring overlay
        color='white', lw=1.0, ls=':', alpha=0.6, #plot a dotted line at the radial position corresponding to the outer boundary of the fresnel zone ring overlay
        label=f'Fresnel Z1 (±{mean_fresnel:.2f} m)') #add a label for the Fresnel zone ring overlay to the legend

ax.legend(loc='lower left', fontsize=7, framealpha=0.5,
          bbox_to_anchor=(-0.15, -0.12)) #adds a legend to the plot in the lower left corner
fig.text(0.01, 0.01,
         f"Mean RH: {mean_RH:.2f} m  |  Fresnel Z1 radius: {mean_fresnel:.2f} m",
         fontsize=7, color='gray') #adds a text annotation to the figure with the mean RH and mean Fresnel zone radius values for additional context 

# ── Colorbar ──────────────────────────────────────────────────────────────────
cbar = plt.colorbar(pc, ax=ax, pad=0.12) #adds a colorbar to the plot based on the pcolormesh object
tick_centers = (boundaries[:-1] + boundaries[1:]) / 2 #calculate the centers of the color zones for placing the tick marks on the colorbar, which is done by taking the average of the boundaries for each zone to determine the appropriate position for the tick marks that correspond to each range of Fresnel zone radii represented by the colors in the colormap
cbar.set_ticks(tick_centers) #set the tick positions on the colorbar to the calculated centers of the color zones
cbar.set_ticklabels([f"{boundaries[i]:.1f}–{boundaries[i+1]:.1f} m" #set the tick labels on the colorbar to indicate the range of fresnel zone 1 radii that correspond to each color zone
                     for i in range(n_zones)])
cbar.ax.tick_params(labelsize=7) #adjust the font size of the colorbar tick labels for better readability
cbar.set_label('Fresnel Zone 1 Radius (m)', fontsize=9) #set the label for the colorbar to indicate that it represents the Fresnel zone 1 radius in meters, providing context for the color-coding in the polar diagram

plt.title("Polar Diagram — Fresnel Zone 1 Radius (200°–325°)") #sets the title of the plot

# ── Animation ─────────────────────────────────────────────────────────────────
nuuk_by_azim = {} #creates a dictionary to store the parsed rows from the CSV file
for r in nuuk_rows:
    az = int(round(r["azim"]))
    nuuk_by_azim[az] = r
#above code creates a dictionary where the keys are rounded integer values of the azimuth angles from the parsed rows/file, and the values are the corresponding row dictionaries containing the paramters for each observation; this allows for quick lookup of the observation parameters based on the azimuth angle
def update(frame):
    angle = theta_filtered[frame]
    dist  = r_filtered[frame]
    theta_idx = int(angle) - min_deg
    r_idx     = int(dist) - 10
#above code calculates the indices for the theta and radial bins based on the current frame's azimuth and RH values
    az_key = int(round(angle))
    row    = nuuk_by_azim.get(az_key)
    if row is not None:
        fresnel_val = fresnel_radius_gnssr(
            1, row["freq"], row["RH"], (row["emin"] + row["emax"]) / 2
        )
    else:
        fresnel_val = mean_fresnel

    if 0 <= theta_idx < angular_range and 0 <= r_idx < n_r_bins:
        scan[theta_idx, r_idx] = fresnel_val

    pc.set_array(scan.T.ravel())
    return (pc,)

ani = animation.FuncAnimation(
    fig, update,
    frames=len(theta_filtered),
    interval=30,
    blit=True,
    repeat=False
)
#above code creates an animation using FuncAnimation from the matplotlib.animation module
plt.show()
