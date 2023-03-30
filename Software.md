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
  img = Image.open("Captura_Piezas.jpg")

  print(img.size)

  #Corta la imagen
  img_cropped = img.crop((left, top, right, bottom))

  #Create the "predicciones" folder if it doesn't exist
  if not os.path.exists("predicciones"):
  os.makedirs("predicciones")

  #Save the cropped image to a file in the "predicciones" folder
  img_cropped.save("predicciones/" + name + ".jpg")
  return img_cropped
```
```py
def takePhoto():
  #Conecta con la camara
  cap = cv2.VideoCapture(0)

  #Obtiene el ancho y alto de la imagen
  ret, frame = cap.read()

  #Guarda la imagen
  cv2.imwrite("Captura_Piezas.jpg", frame)
  cap.release()
```
```py
def allPuzzles():
  ancho = 60
  alto = 55

  refX1 = 130
  refX2 = refX1+ancho
  refY1 = 85
  refY2 = refY1+alto

  Izq1 = recortaPuzzles(refX1, refY1, refX2, refY2, "A") #Ancho: 60, Alto: 55
  Izq2 = recortaPuzzles(refX1, refY1 + alto, refX2, refY2 + alto, "B")
  Izq3 = recortaPuzzles(refX1 - 0.075*ancho, refY1 + 1.9*alto, refX2 - 0.075*ancho, refY2 + 1.9*alto, "C")
  Izq4 = recortaPuzzles(refX1 - 0.075*ancho, refY1 + 2.7*alto, refX2 - 0.075*ancho, refY2 + 2.7*alto, "D")
  Izq5 = recortaPuzzles(refX1 - 0.125*ancho, refY1 + 3.7*alto, refX2 - 0.125*ancho, refY2 + 3.7*alto, "E")
  Izq6 = recortaPuzzles(refX1 - 0.125*ancho, refY1 + 4.6*alto, refX2 - 0.125*ancho, refY2 + 4.6*alto, "F")

  ancho = 55
  alto = 50

  refX1 = 465
  refX2 = refX1+ancho
  refY1 = 90
  refY2 = refY1+alto

  Der1 = recortaPuzzles(refX1, refY1, refX2, refY2, "G")
  Der2 = recortaPuzzles(refX1, refY1 + alto, refX2, refY2 + alto, "H")
  Der3 = recortaPuzzles(refX1 - 0*ancho, refY1 + 2*alto, refX2 - 0*ancho, refY2 + 2*alto, "I")
  Der4 = recortaPuzzles(refX1 - 0*ancho, refY1 + 3*alto, refX2 - 0*ancho, refY2 + 3*alto, "J")
  Der5 = recortaPuzzles(refX1 - 0*ancho, refY1 + 4*alto, refX2 - 0*ancho, refY2
+ 4*alto, "K")
  Der6 = recortaPuzzles(refX1 - 0*ancho, refY1 + 4.75*alto, refX2 - 0*ancho, refY2 + 4.75*alto, "L")
```

## Inteligencia Artificial
```Matlab
function [out1,out2,out3,out4,out5,out6,out7,out8,out9,out10,out11,out12] = AI(ruta)
% Definir el tamaño de entrada de las imágenes
inputSize = [227 227 3];
% Verificar si ya existen los datos del modelo entrenado
if exist('modelo_entrenado.mat', 'file')
  % Cargar los datos del modelo desde el archivo
  load('modelo_entrenado.mat');
else
  % Crear y entrenar la red neuronal
  imds = imageDatastore('Imagenes', ...
    'IncludeSubfolders',true, ...
    'LabelSource','foldernames');

  [imdsTrain,imdsValidation] = splitEachLabel(imds,0.7,'randomized');
  prediccionesImds = imageDatastore('predicciones');

  numTrainImages = numel(imdsTrain.Labels);
  idx = randperm(numTrainImages,10);

  % LOAD PRETRAINED
  net = alexnet;
  analyzeNetwork(net);
  inputSize = net.Layers(1).InputSize;

  % REPLACE FINAL LAYERS
  layersTransfer = net.Layers(1:end-3);
  numClasses = numel(categories(imdsTrain.Labels));

  layers = [
  layersTransfer
  fullyConnectedLayer(numClasses,'WeightLearnRateFactor',20,'BiasLearnRateFacto
r',20)
  softmaxLayer
  classificationLayer];
  % TRAIN NETWORK
  pixelRange = [-30 30];
  imageAugmenter = imageDataAugmenter( ...
    'RandXReflection',true, ...
    'RandXTranslation',pixelRange, ...
    'RandYTranslation',pixelRange);
  augimdsTrain = augmentedImageDatastore(inputSize(1:2),imdsTrain, ...
    'DataAugmentation',imageAugmenter);

  augimdsValidation = augmentedImageDatastore(inputSize(1:2),imdsValidation);
  options = trainingOptions('sgdm', ...
    'MiniBatchSize',12, ...
    'MaxEpochs',25, ...
    'InitialLearnRate',1e-4, ...
    'Shuffle','every-epoch', ...
    'ValidationData',augimdsValidation, ...
    'ValidationFrequency',4, ...
    'Verbose',false, ...
    'Plots','training-progress');

  netTransfer = trainNetwork(augimdsTrain,layers,options);
  
  % Guardar los datos del modelo entrenado en un archivo .mat
  save('modelo_entrenado.mat', 'netTransfer');
end
```
En esta sección del programa se tienen dos opciones, si ya se tiene un modelo entrenado se hace uso de este para que los resultados sean consistentes y se pueda mantener una memoria de entrenamiento. El segundo caso es cuando no existe un modelo entrenado, para este se busca crear un nuevo modelo de entrenamiento para el cual se usan las primeras capas del codigo de reconocimiento de imagenes "Alexnet" y se especifican opciones de entrenamiento como las epocas de entrenamiento, la frecuencia de validación y las imagenes para entrenar. La manipulación de estas opciones y el entrenamiento con imagenes aleatorias pueden permitir un modelo de entrenamiento con una precision alta o en el caso del sistema presentado, un modelo con 100% de precisión.

```Matlab
%% CLASIFY VALIDATION IMAGES

YPred = classify(netTransfer, prediccionesImds);
out1 = int64(YPred(1));

out2=int64(YPred(2));
out3=int64(YPred(3));
out4=int64(YPred(4));
out5=int64(YPred(5));
out6=int64(YPred(6));
out7=int64(YPred(7));
out8=int64(YPred(8));
out9=int64(YPred(9));
out10=int64(YPred(10));
out11=int64(YPred(11));
out12=int64(YPred(12));
disp(out1);
disp(out2);
disp(out3);
disp(out4);
disp(out5);
disp(out6);
disp(out7);
disp(out8);
disp(out9);
disp(out10);
disp(out11);
disp(out12);
end
```
Finalmente, con la ayuda del modelo entrenado se hace la predicción de una carpeta especifica en la cual se almacenan imagenes para la solución de un proceso de ensamblado. Esta predicción se maneja en la variable YPred como una matriz por lo cual para el envio correcto de datos a el programa de solución de python se convierten los datos a enteros y se designan en diferentes variables.

## Comunicación API Engine
```Matlab
  result = result1,result2,result3,result4,result5,result6,result7,result8,result9,result10,result11,result12=m.AI("C:/Users/josav/Desktop/emprendimiento/predicciones", nargout=12)
  print(result1,result2,result3,result4,result5,result6,result7,result8,result9,result10,result11,result12)
  listPuzzle = list(result)
  print(listPuzzle)
```
Utiliza el API Engine de Matlab para poder utilizar los resultados del programa anterior y ordenarlos en una lista para que luego puedan utilizarse estos valores por el secuenciador de imágenes. Esta parte del programa se encuentra en el main().

## Proyección del Proceso
Esta parte del programa se basa en utilizar la matriz generada por el API Engine para luego mostrar una imagen del tablero guardada en el proyector a la cual se le agregan dos tipo de cuadrados verdes:
1. Este depende del secuenciador que cada vez que se muestra una ventanilla con la imagen del tablero, agrega un cuadrado verde que va de la mano de un orden predeterminado.
2. Este siguiente cuadrado depende del índice de la matriz mencionada anteriormente, para que vaya colocándolo en base a la posición en la que se encuentran las piezas y también va de la mano del secuenciador del punto anterior.
```py
def addSquare(image, x, y):
  # Convierte la imagen a un array de numpy
  img = np.array(image)

  # Define el tamaño del cuadrado
  size = 70

  # Define el color del cuadrado a verde
  color = (0, 255, 0)

  # Dibuja el cuadrado en la imagen
  cv2.rectangle(img, (x - size, y - size), (x + size, y + size), color, -1)

  # Regresa la imagen
  return img
```
```py
def showImage(image, location):
  x = location[0]
  y = location[1]

  #Agrega el cuadrado a la imagen
  img = addSquare(image, x, y)

  # Ajusta el tamaño de la ventana
  cv2.namedWindow('image', cv2.WINDOW_NORMAL)
  cv2.setWindowProperty('image', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

  # Muestra la imagen
  cv2.imshow('image', img)

  # Espera a que se presione una tecla
  cv2.waitKey(0)

  # Cierra la ventana
  cv2.destroyAllWindows()
```
```py
def position(timer):
  if timer == 12:
    Position = (720, 635)
  elif timer == 11:
    Position = (885, 635)
  elif timer == 10:
    Position = (1045, 635)
  elif timer == 9:
    Position = (1210, 635)
  elif timer == 8:
    Position = (720, 480)
  elif timer == 7:
    Position = (885, 480)
  elif timer == 6:
    Position = (1045, 480)
  elif timer == 5:
    Position = (1210, 480)
  elif timer == 4:
    Position = (720, 330)
  elif timer == 3:
    Position = (885, 330)
  elif timer == 2:
    Position = (1045, 330)
  elif timer == 1:
    Position = (1210, 330)
  return Position
```
```py
def otherGreenSq(time, lista):
  coord = lista.index(time)

  if coord == 11:
    location = (350, 75)
    return location
  elif coord == 10:
    location = (350, 235)
    return location
  elif coord == 9:
    location = (350, 410)
    return location
  elif coord == 8:
    location = (350, 575)
    return location
  elif coord == 7:
    location = (350, 750)
    return location
  elif coord == 6:
    location = (350, 910)
    return location

  elif coord == 5:
    location = (1580, 75)
    return location
  elif coord == 4:
    location = (1580, 235)
    return location
  elif coord == 3:
    location = (1580, 410)
    return location
  elif coord == 2:
    location = (1580, 575)
    return location
  elif coord == 1:
    location = (1580, 750)
    return location
  elif coord == 0:
    location = (1580, 910)
    return location
```
```py
def secuency(i, timer, lista):
  punto = position(timer)
  image_path = "Tablero_ESTE.jpg"
  img = cv2.imread(image_path, cv2.IMREAD_COLOR)

  positionOut = otherGreenSq(timer, lista)
  x = positionOut[0]
  y = positionOut[1]

  if i == 6:
    Izq1 = addSquare(img, x, y)
    showImage(Izq1, punto)
  elif i == 5:
    Izq2 = addSquare(img, x, y)
    showImage(Izq2, punto)
  elif i == 4:
    Izq3 = addSquare(img, x, y)
    showImage(Izq3, punto)
  elif i == 3:
    Izq4 = addSquare(img, x, y)
    showImage(Izq4, punto)
  elif i == 2:
    Izq5 = addSquare(img, x, y)
    showImage(Izq5, punto)
  elif i == 1:
    Izq6 = addSquare(img, x, y)
    showImage(Izq6, punto)

  elif i == 12:
    Der1 = addSquare(img, x, y)
    showImage(Der1, punto)
  elif i == 11:
    Der2 = addSquare(img, x, y)
    showImage(Der2, punto)
  elif i == 10:
    Der3 = addSquare(img, x, y)
    showImage(Der3, punto)
  elif i == 9:
    Der4 = addSquare(img, x, y)
    showImage(Der4, punto)
  elif i == 8:
    Der5 = addSquare(img, x, y)
    showImage(Der5, punto)
  elif i == 7:
    Der6 = addSquare(img, x, y)
    showImage(Der6, punto) 
```

## Programa Principal
```py
def main():
  #manda a llamar recolección
  takePhoto()
  allPuzzles()

  # matlab
  result = result1,result2,result3,result4,result5,result6,result7,result8,result9,result10,result11,result12=m.AI("C:/Users/josav/Desktop/emprendimiento/predicciones", nargout=12)
  print(result1,result2,result3,result4,result5,result6,result7,result8,result9,result10,result11,result12)
  listPuzzle = list(result)
  print(listPuzzle)

  # llamada a proyección
    time = 1
    matrixNum = 0
    #Este imput es el que cambia con lo de Matlab
    while True:
      pieza = listPuzzle[matrixNum]
      matrixNum += 1
      print(pieza)
      secuency(pieza, time, listPuzzle)
      time += 1
      if time == 13:
        exit()

if __name__ == "__main__":
  main()
```
Manda a llamar a las demás funciones para habilitar su uso y obtener el resultado deseado.

# [Regresar a Home](https://github.com/Rodri4s/Emprendimiento-Tecnologico/wiki)