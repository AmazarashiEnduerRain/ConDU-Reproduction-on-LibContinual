As an old dataset (2010) with 40 GB size, it's hard to download from the official link. So it is reasonable to download it from: https://huggingface.co/datasets/1aurent/SUN397.

And then, for the reason that HuggingFace has forbidden the use of py scripts in the repo, I made a script to generate the dataset. You can use the execution.py.

Also, because stanford_cars dataset need to be downloaded mannualy, if you download it from the HuggingFace and you also need to use the script to generate dataset. Just change the path.

But attention that the script can only been used when you have GPU.