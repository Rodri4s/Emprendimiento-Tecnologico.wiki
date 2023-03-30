## Diagrama de Flujo
![](https://github.com/Rodri4s/Emprendimiento-Tecnologico/blob/main/Imagenes/Diagrama%20de%20Flujo.jpg)  
En la imagen anterior se puede observar un diagrama de flujo que demuestra cómo se fue desarrollando la programación del proyecto a través de tres programas principales, los cuales se irán explicando más adelante.  

Los programas realizados para este proyecto se realizaron en dos lenguajes de programación: **Python** y **Matlab.**
## Librerías Importadas  
Para este programa se utilizan las siguientes librerías:
* **OpenCV:** permite utilizar cualquier formato de imágenes en el programa, permitir su secuencia de ventanillas y habilitar la conexión con la cámara.
* **Numpy:** permite convertir las imágenes en listas para poder navegar a través de sus pixeles.
* **Image, tkinter:** permite editar las imágenes a través de sus pixeles.
* **MatlabEngine:** autoriza el uso del MatlabEngine, sus funciones y permitir la conexión entre los programas de Matlab y Python.
* **OS:** da permiso para modificar las direcciones de las librerías en las que se encuentra el programa. Como guardar archivos en una carpeta deseada y entre otras cosas.
```py
import cv2
from matplotlib import pyplot as plt
import matlab.engine
m= matlab.engine.start_matlab()
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
import os
```

## Recolección de Piezas
La primer parte del programa se basa en la comunicación con la WebCam y su activación para tomar una foto para luego cortar las ubicaciones en donde se encuentran las 12 piezas del rompecabezas y guardarlas en una carpeta llamada “predicciones” para que luego el programa de inteligencia artificial pueda utilizarlo.
```py
def recortaPuzzles(left, top, right, bottom, name):
  #Abre la imagen
> img = Image.open("Captura_Piezas.jpg")

> print(img.size)

> #Corta la imagen
> img_cropped = img.crop((left, top, right, bottom))

> #Create the "predicciones" folder if it doesn't exist
> if not os.path.exists("predicciones"):
> os.makedirs("predicciones")

> #Save the cropped image to a file in the "predicciones" folder
> img_cropped.save("predicciones/" + name + ".jpg")
> return img_cropped
```

## Inteligencia Artificial
## Comunicación API
## Proyección del Proceso

# [Regresar a Home](https://github.com/Rodri4s/Emprendimiento-Tecnologico/wiki)