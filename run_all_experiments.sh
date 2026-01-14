#!/bin/bash

# Full 16-Site Leave-One-Site-Out Experiment Batch
# Generated automatically by check_sources.py

echo 'Running Target: KKI'
../.venv/bin/python run_pipeline.py --target KKI --sources UM,USM,UCLA,Olin,MaxMun,Trinity,NYU,Leuven,Stanford,Yale,Pitt,SDSU,Caltech,CMU,SBL --epochs 100 --gpu 0

echo 'Running Target: Leuven'
../.venv/bin/python run_pipeline.py --target Leuven --sources UCLA,Trinity,NYU,Olin,SDSU,Pitt,USM,Yale,MaxMun,UM,Stanford,CMU,SBL,Caltech,KKI --epochs 100 --gpu 0

echo 'Running Target: MaxMun'
../.venv/bin/python run_pipeline.py --target MaxMun --sources USM,Olin,UCLA,UM,Pitt,Yale,Trinity,Stanford,CMU,NYU,Leuven,SDSU,KKI,Caltech,SBL --epochs 100 --gpu 0

echo 'Running Target: Pitt'
../.venv/bin/python run_pipeline.py --target Pitt --sources NYU,USM,Yale,UCLA,Olin,MaxMun,UM,CMU,Leuven,Caltech,SDSU,Trinity,Stanford,SBL,KKI --epochs 100 --gpu 0

echo 'Running Target: Trinity'
../.venv/bin/python run_pipeline.py --target Trinity --sources UCLA,Olin,Leuven,USM,NYU,Yale,UM,MaxMun,Pitt,Stanford,SDSU,KKI,SBL,CMU,Caltech --epochs 100 --gpu 0

echo 'Running Target: Yale'
../.venv/bin/python run_pipeline.py --target Yale --sources UCLA,NYU,USM,Olin,Pitt,SDSU,MaxMun,Trinity,Leuven,CMU,UM,Stanford,Caltech,KKI,SBL --epochs 100 --gpu 0

echo 'Running Target: UM'
../.venv/bin/python run_pipeline.py --target UM --sources Stanford,MaxMun,USM,Olin,UCLA,Pitt,Trinity,KKI,NYU,SDSU,Yale,Leuven,Caltech,SBL,CMU --epochs 100 --gpu 0

echo 'Running Target: UCLA'
../.venv/bin/python run_pipeline.py --target UCLA --sources Yale,Olin,NYU,USM,MaxMun,Leuven,Trinity,SDSU,Pitt,UM,Stanford,CMU,Caltech,KKI,SBL --epochs 100 --gpu 0

echo 'Running Target: USM'
../.venv/bin/python run_pipeline.py --target USM --sources MaxMun,Olin,UCLA,Yale,Pitt,UM,NYU,Trinity,Leuven,SDSU,CMU,Stanford,Caltech,KKI,SBL --epochs 100 --gpu 0

echo 'Running Target: NYU'
../.venv/bin/python run_pipeline.py --target NYU --sources Pitt,Yale,UCLA,USM,Olin,SDSU,Leuven,Trinity,UM,CMU,MaxMun,Stanford,Caltech,KKI,SBL --epochs 100 --gpu 0

echo 'Running Target: Caltech'
../.venv/bin/python run_pipeline.py --target Caltech --sources Pitt,USM,CMU,UCLA,NYU,MaxMun,Leuven,Yale,SDSU,UM,Olin,SBL,Stanford,Trinity,KKI --epochs 100 --gpu 0

echo 'Running Target: CMU'
../.venv/bin/python run_pipeline.py --target CMU --sources Pitt,UCLA,USM,NYU,MaxMun,Yale,Caltech,Olin,Leuven,SBL,SDSU,Trinity,UM,Stanford,KKI --epochs 100 --gpu 0

echo 'Running Target: Olin'
../.venv/bin/python run_pipeline.py --target Olin --sources USM,UCLA,MaxMun,Yale,Trinity,NYU,Pitt,UM,Leuven,Stanford,SDSU,KKI,CMU,Caltech,SBL --epochs 100 --gpu 0

echo 'Running Target: SBL'
../.venv/bin/python run_pipeline.py --target SBL --sources Pitt,Leuven,CMU,NYU,UCLA,Trinity,Caltech,SDSU,UM,Olin,USM,MaxMun,Stanford,Yale,KKI --epochs 100 --gpu 0

echo 'Running Target: SDSU'
../.venv/bin/python run_pipeline.py --target SDSU --sources UCLA,NYU,Yale,Leuven,Olin,USM,Pitt,Stanford,Trinity,UM,MaxMun,Caltech,CMU,SBL,KKI --epochs 100 --gpu 0

echo 'Running Target: Stanford'
../.venv/bin/python run_pipeline.py --target Stanford --sources UM,UCLA,Olin,Trinity,SDSU,MaxMun,Pitt,USM,NYU,Leuven,Yale,KKI,Caltech,SBL,CMU --epochs 100 --gpu 0

