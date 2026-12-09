팀 모노끼 / 20191267 이승수

pycharm community edition 2025.2.4로 실행하였습니다.


1. 파이썬 실행 가상환경 만들기
pycharm 터미널에서 
conda create -n rl_env python=3.10 -y

conda activate rl_env

cd 파일경로명

3. 실행 라이브러리 만들기
pycharm 터미널에서 

pip install gymnasium 

pip install torch

pip install stable_baselines3

pip install pygame


3. 파일 실행시키기
pycharm 터미널에서

python PPO_train.py

4. Deep Learing 모델 다운로드 링크

   
<실험1>
https://github.com/iioo233/sogangRL/blob/main/models/ppo_coin_rpg_z_seed1263429713_1.zip
https://github.com/iioo233/sogangRL/blob/main/models/ppo_coin_rpg_z_seed2074261858_1.zip
https://github.com/iioo233/sogangRL/blob/main/models/ppo_coin_rpg_z_seed259786413_1.zip

<실험2>
https://github.com/iioo233/sogangRL/blob/main/models/ppo_coin_rpg_z_seed1263429713_2.zip
https://github.com/iioo233/sogangRL/blob/main/models/ppo_coin_rpg_z_seed2074261858_2.zip
https://github.com/iioo233/sogangRL/blob/main/models/ppo_coin_rpg_z_seed259786413_2.zip

<실험3>
https://github.com/iioo233/sogangRL/blob/main/models/ppo_coin_rpg_z_seed1263429713_3.zip
https://github.com/iioo233/sogangRL/blob/main/models/ppo_coin_rpg_z_seed2074261858_3.zip
https://github.com/iioo233/sogangRL/blob/main/models/ppo_coin_rpg_z_seed259786413_3.zip
