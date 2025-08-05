# TODO
## Fragen 
Soll ich die Normal predictions schon, 
in `visual_hull()` einfügen, 
wobei ich auch direkt die Depth einfügen könnte, 
dafür würde ich dann noch `GeometryReconstruction` struct 
`torch::Tensor normals;` hinzufügen oder soll ich die Normal und ggf. auch Depth Map erst in `render()` einfügen/erstellen, weil ja immer noch `rift::computeVertexNormals(vertices, normals, faces)` in beiden faellen aufgerufen wird oder soll ich dann hier 
`GeometryModule::compute_geometry` die normals setzen woebi ich `rift::computeVertexNormals` weglasse wuerde ?

## High Prio
1. make pcd out of predictions 
    look for okay normals and good depth scaling 
2. fuse pcd into global space 
    and apply further post processing 
2. get Telepräsenzpipline to run with these normals
    maybe also the depth too 

## Low Prio 

# Remote access to pool or other worksation
1. general connection into the uni network  
```bash 
$ TERM=xterm-256color ssh peplaul0@login-stud.informatik.uni-bonn.de
```
2. to specify a pc: 
```bash 
$ ssh full-pc-name.informatik.uni-bonn.de 
  e.g. 
$ ssh pool-u-042-01.informatik.uni-bonn.de
  e.g. with a specific account 
$ ssh student-peplau@muntanitz.informatik.uni-bonn.de
``` 
Full pc names: 
https://gsg.informatik.uni-bonn.de/doku.php?id=en::pool:u1.042

## muntanitz pc: 
user: student-peplau
pwd: wie immer 
tür code: 3927
raum: 3.035a

# How to run RIFTCast *app
```
$ cd /thesis/vci/RIFTCast
$ /snap/bin/cmake . -B build
$ /snap/bin/cmake --build build --parallel --target RIFTCast_app
$ ./bin/RIFTCast_app
```
# DIARY 

## Week 1


## Week 2


## Week 3


## Week 4


## Week 5


## Week 6


## Week 7


## Week 8


## Week 9


## Week 10


## Week 11


## Week 12


## Week 13


## Week 14


## Week 15


## Week 16


## Week 17


## Week 18


## Week 19


## Week 20