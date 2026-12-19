tensorboard --logdir="./writer" --host="0.0.0.0" --port=6006


## Train
--n_index=40 --num_episodes=150 --max_steps=100 --curr_fl_task=MNIST --tensorboard
writer/MNIST/40/20250519-091705 ##2080super上 已完成 
准备在自己电脑上重新跑一次 writer/MNIST/40/20250522-100116 正在跑

--n_index=40 --num_episodes=150 --max_steps=100 --curr_fl_task=MNIST --is_noniid --tensorboard
writer/MNIST/40/20250520-223601 ##自己电脑上 已完成 已经复制到这里

--n_index=40 --num_episodes=150 --max_steps=100 --curr_fl_task=cifar10 --tensorboard
writer/cifar10/40/20250520-224611 ##2080super上 已完成

--n_index=40 --num_episodes=150 --max_steps=150 --curr_fl_task=tmd --tensorboard
writer/tmd/40/20250515-103652 ##2080super上 已完成



## Test
--n_index=40 --max_steps=100 --curr_fl_task=MNIST
writer/MNIST/40/20250519-091705

--n_index=40 --max_steps=100 --curr_fl_task=MNIST --is_noniid 
writer/MNIST/40/20250520-223601

--n_index=40 --max_steps=100 --curr_fl_task=cifar10
writer/cifar10/40/20250520-224611

--n_index=40 --max_steps=150 --curr_fl_task=tmd
writer/tmd/40/20250515-103652