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

# How to run RIFTCast_app
```
$ cd /thesis/vci/RIFTCast 
$ cmake . -B build  or cmake -DCMAKE_BUILD_TYPE=Debug . -B build // debug info
$ cmake --build build --parallel --target RIFTCast_app
$ ./bin/RIFTCast_app
``` 