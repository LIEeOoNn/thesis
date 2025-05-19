# High Prio
1. setup ssh access to Pool Pc
2. getting GeoWizard to run on Pool-GPUs
3. test GeoWizard on vci dataset
    1. test on full image  (normal image) 
    2. test on only object (masked with rgb) 
    3. eval which prediction is more acc 
- get Telepräsenzpipline to run 
    (need to wait for that on Markus progress)

# Low Prio 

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

# How to install geowiz on muntanitz 


