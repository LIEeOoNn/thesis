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

# Remote access to pool





ssh connection pool: 
```bash 
$ shh [username]@[ssh-server]
```

ssh dynamic proxy 
1. create tunnel 
```bash
$ ssh -Dlocalhost:8888 username@login-stud.informatik.uni-bonn.de
```
replace "username" with your user name 
2. use tunnel 
Config in your web browser `localhost:8888` as the Socks V5 proxy. 
