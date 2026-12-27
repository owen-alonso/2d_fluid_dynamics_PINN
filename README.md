# Project Overview

This is a PINN that takes in:
a horizontal position (x),
vertical position (y),
and a time value (t),
and outputs:
a horizontal velocity (u),
a vertical velocity (v),
and a pressure (p) at that point.

To train it, use training.py and give a number of training steps.
To get an output, use output.py. This will display the output of a 1 x 1 grid of positions over time, containing in total 10,000 total data points.
The output data will be displayed using matplotlib as 3 graphs showing: 
(1) a normalized vector field for the fluid velocity at each point,
(2) the magnitude for each of those vectors,
and (3) a map of the pressure at each point, as predicted by the model.
