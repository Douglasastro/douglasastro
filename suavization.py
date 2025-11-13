from astropy.io import fits
import numpy as np
from scipy.ndimage import gaussian_filter

# Carregar cubo
cube = fits.open('cubo_cortado.fits')
data = cube[1].data.copy()

# Suavização espacial
smoothed = gaussian_filter(data, sigma=(0,1,1))  # Só nos eixos XY

# Suavização espectral
smoothed = gaussian_filter(smoothed, sigma=(1.5,0,0))  # Só no eixo espectral

# Salvar
cube[1].data = smoothed
cube.writeto('IRAS10039-3338_smoothed.fits', overwrite=True)
cube.close()

