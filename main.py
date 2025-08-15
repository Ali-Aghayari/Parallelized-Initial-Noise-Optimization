import json
import logging
import os

import blobfile as bf
import torch
from datasets import load_dataset
from pytorch_lightning import seed_everything
from tqdm import tqdm

from arguments import parse_args
from models import get_model, get_multi_apply_fn
from rewards import get_reward_losses
from training import LatentNoiseTrainer, get_optimizer


def main(args):
    seed_everything(args.seed)
    bf.makedirs(f"{args.save_dir}/logs/{args.task}")
    # Set up logging and name settings
    logger = logging.getLogger()
    settings = (
        f"{args.model}{'_' + args.prompt if args.task == 't2i-compbench' else ''}"
        f"{'_no-optim' if args.no_optim else ''}_{args.seed if args.task != 'geneval' else ''}"
        f"_lr{args.lr}_gc{args.grad_clip}_iter{args.n_iters}"
        f"_reg{args.reg_weight if args.enable_reg else '0'}"
        f"{'_pickscore' + str(args.pickscore_weighting) if args.enable_pickscore else ''}"
        f"{'_clip' + str(args.clip_weighting) if args.enable_clip else ''}"
        f"{'_hps' + str(args.hps_weighting) if args.enable_hps else ''}"
        f"{'_imagereward' + str(args.imagereward_weighting) if args.enable_imagereward else ''}"
        f"{'_aesthetic' + str(args.aesthetic_weighting) if args.enable_aesthetic else ''}"
    )
    file_stream = open(f"{args.save_dir}/logs/{args.task}/{settings}.txt", "w")
    handler = logging.StreamHandler(file_stream)
    formatter = logging.Formatter("%(asctime)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel("INFO")
    consoleHandler = logging.StreamHandler()
    consoleHandler.setFormatter(formatter)
    logger.addHandler(consoleHandler)
    logging.info(args)
    if args.device_id is not None:
        logging.info(f"Using CUDA device {args.device_id}")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id
    device = torch.device("cuda")
    if args.dtype == "float32":
        dtype = torch.float32
    elif args.dtype == "float16":
        dtype = torch.float16
    # Get reward losses
    reward_losses = get_reward_losses(args, dtype, device, args.cache_dir)

    # Get model and noise trainer
    pipe = get_model(
        args.model, dtype, device, args.cache_dir, args.memsave, args.cpu_offloading
    )
    trainer = LatentNoiseTrainer(
        reward_losses=reward_losses,
        model=pipe,
        n_iters=args.n_iters,
        n_inference_steps=args.n_inference_steps,
        seed=args.seed,
        save_all_images=args.save_all_images,
        device=device,
        no_optim=args.no_optim,
        regularize=args.enable_reg,
        regularization_weight=args.reg_weight,
        grad_clip=args.grad_clip,
        log_metrics=args.task == "single" or not args.no_optim,
        imageselect=args.imageselect,
    )

    # Create latents
    if args.model == "flux":
        # currently only support 512x512 generation
        shape = (1, 16 * 64, 64)
    elif args.model != "pixart":
        height = pipe.unet.config.sample_size * pipe.vae_scale_factor
        width = pipe.unet.config.sample_size * pipe.vae_scale_factor
        shape = (
            1,
            pipe.unet.in_channels,
            height // pipe.vae_scale_factor,
            width // pipe.vae_scale_factor,
        )
    else:
        height = pipe.transformer.config.sample_size * pipe.vae_scale_factor
        width = pipe.transformer.config.sample_size * pipe.vae_scale_factor
        shape = (
            1,
            pipe.transformer.config.in_channels,
            height // pipe.vae_scale_factor,
            width // pipe.vae_scale_factor,
        )
    enable_grad = not args.no_optim
    if args.enable_multi_apply:
        multi_apply_fn = get_multi_apply_fn(
            model_type=args.multi_step_model,
            seed=args.seed,
            pipe=pipe,
            cache_dir=args.cache_dir,
            device=device,
            dtype=dtype,
        )
    else:
        multi_apply_fn = None

    if args.task == "single":
        init_latents = torch.randn(shape, device=device, dtype=dtype)
        latents = torch.nn.Parameter(init_latents, requires_grad=enable_grad)
        optimizer = get_optimizer(args.optim, latents, args.lr, args.nesterov)
        save_dir = f"{args.save_dir}/{args.task}/{settings}/{args.prompt[:150]}"
        os.makedirs(f"{save_dir}", exist_ok=True)
        init_image, best_image, total_init_rewards, total_best_rewards = trainer.train(
            latents, args.prompt, optimizer, save_dir, multi_apply_fn
        )
        best_image.save(f"{save_dir}/best_image.png")
        init_image.save(f"{save_dir}/init_image.png")
    elif args.task == "example-prompts":
        fo = open("assets/example_prompts.txt", "r")
        prompts = fo.readlines()
        fo.close()

        seeds = [0, 50, 44, 13, 90]
        seed_pool = torch.randint(0, 501, (500,)).tolist()
        seed_ptr = 0
        reno_base = False
        random_init = False
        random_optim = False
        resample = False

        best_image_name = "best_image"
        init_image_name = "init_image"
        if reno_base:
            seeds = seeds[:1]
            best_image_name += "_reno_base"
            init_image_name += "_reno_base"
        elif random_init:
            best_image_name += "_random_init"
            init_image_name += "_random_init"
        elif random_optim:
            best_image_name += "_fixed_init"
            init_image_name += "_fixed_init"
        elif not resample:
            best_image_name += "_both_random"
            init_image_name += "_both_random"
        else:
            best_image_name += "_resampled"
            init_image_name += "_resampled"


        for i, prompt in tqdm(enumerate(prompts)):
            best_reward = 1e10
            best_seed_rewards = None
            best_seed_init_rewards = None
            best_seed_image = None
            best_seed_init_image = None
            n_resampling = 3
            rng_states = 5*[torch.zeros(1)]
            resampled_latents = 5*[None]
            resampled_best_latents = 5*[None]
            resampled_rewards = 5*[None]
            resampled_best_rewards = 5*[None]
            resampled_best_image = 5*[None]
            resampled_best_image_pil = 5*[None]
            if not resample:
                for seed in seeds:
                    if reno_base:
                        seed_everything(seeds[0])
                        init_latents = torch.randn(shape, device=device, dtype=dtype)
                        latents = torch.nn.Parameter(init_latents, requires_grad=enable_grad)
                        optimizer = get_optimizer(args.optim, latents, args.lr, args.nesterov)
                    elif random_init:
                        seed_everything(seed)
                        # Get new latents and optimizer
                        init_latents = torch.randn(shape, device=device, dtype=dtype)
                        latents = torch.nn.Parameter(init_latents, requires_grad=enable_grad)
                        optimizer = get_optimizer(args.optim, latents, args.lr, args.nesterov)
                        seed_everything(seeds[0])
                    elif random_optim:
                        seed_everything(seeds[0])
                        init_latents = torch.randn(shape, device=device, dtype=dtype)
                        latents = torch.nn.Parameter(init_latents, requires_grad=enable_grad)
                        optimizer = get_optimizer(args.optim, latents, args.lr, args.nesterov)
                        seed_everything(seed)
                    else:
                        seed_everything(seed)
                        init_latents = torch.randn(shape, device=device, dtype=dtype)
                        latents = torch.nn.Parameter(init_latents, requires_grad=enable_grad)
                        optimizer = get_optimizer(args.optim, latents, args.lr, args.nesterov)
                        seed_everything(seed)


                    prompt = prompt.strip()
                    name = f"{i:03d}_{prompt[:150]}.png"
                    save_dir = f"{args.save_dir}/{args.task}/{settings}/{name}"
                    os.makedirs(save_dir, exist_ok=True)
                    init_image, best_image, init_rewards, best_rewards , _, _ , _, _ = trainer.train(
                        latents, prompt, optimizer, save_dir, multi_apply_fn
                    )
                    if best_rewards['total'] < best_reward:
                        best_reward = best_rewards['total']
                        best_seed_rewards = best_rewards
                        best_seed_init_rewards = init_rewards
                        best_seed_image = best_image
                        best_seed_init_image = init_image
            else:
                for j in range(n_resampling):
                    
                    if j > 0:

                        ###################################################################################
                        # totals = torch.tensor([item['total'] for item in resampled_rewards])
                        # totals = -totals + 3
                        # probabilities = torch.softmax(totals, dim=0)
                        # sampled_indices = torch.multinomial(probabilities, num_samples=5, replacement=True)
                        ###################################################################################

                        totals = torch.tensor([item['DA'] for item in resampled_rewards])
                        probabilities = torch.softmax(totals, dim=0)
                        sampled_indices = torch.multinomial(probabilities, num_samples=5, replacement=True)
                        

                        # 1) First, create new temporary lists from the old ones
                        resampled_best_latents = [resampled_best_latents[i].clone() 
                                            for i in sampled_indices.tolist()]
                        resampled_best_rewards = [resampled_best_rewards[i].copy() 
                                            for i in sampled_indices.tolist()]
                        resampled_best_image = [resampled_best_image[i].clone() 
                                        for i in sampled_indices.tolist()]
                        resampled_latents = [resampled_latents[i].clone().detach().requires_grad_(True)  
                                    for i in sampled_indices.tolist()]
                        resampled_rewards = [resampled_rewards[i].copy() 
                                    for i in sampled_indices.tolist()]

                        # 2) Clear the old lists to remove their references

                        # for i in reversed(range(len(resampled_latents))):
                        #     del resampled_best_latents[i]
                        #     del resampled_best_rewards[i]
                        #     del resampled_best_image[i]
                        #     del resampled_latents[i]
                        #     del resampled_rewards[i]
                        # resampled_best_latents.clear()
                        # resampled_best_rewards.clear()
                        # resampled_best_image.clear()
                        # resampled_latents.clear()
                        # resampled_rewards.clear()


                        # 3) Reassign your new lists back
                        # resampled_best_latents = new_best_latents
                        # resampled_best_rewards = new_best_rewards
                        # resampled_best_image   = new_best_image
                        # resampled_latents      = new_latents
                        # resampled_rewards      = new_rewards

                        # torch.cuda.empty_cache()
                        # import gc
                        # gc.collect()

                        print("Softmax probabilities:", probabilities.tolist())
                        print("Sampled indices:", sampled_indices.tolist())

                    for k , seed in enumerate(seeds):
                        if j == 0:
                            init_latents = torch.randn(shape, device=device, dtype=dtype)
                            latents = torch.nn.Parameter(init_latents, requires_grad=enable_grad)
                            resampled_latents[k] = latents
                            optimizer = get_optimizer(args.optim, latents, args.lr, args.nesterov)

                        if j > 0:
                            seed_everything(seed_pool[seed_ptr])
                            seed_ptr = (seed_ptr + 1) % len(seed_pool)
                            optimizer = get_optimizer(args.optim, resampled_latents[k], args.lr, args.nesterov)
                        prompt = prompt.strip()
                        name = f"{i:03d}_{prompt[:150]}.png"
                        save_dir = f"{args.save_dir}/{args.task}/{settings}/{name}"
                        os.makedirs(save_dir, exist_ok=True)

                        

                        init_image, resampled_best_image_pil[k], init_rewards, resampled_best_rewards[k] , resampled_rewards[k], resampled_best_image[k] , resampled_latents[k] , resampled_best_latents[k] = trainer.train(
                            resampled_latents[k], prompt, optimizer, save_dir=save_dir, multi_apply_fn=multi_apply_fn, best_image=resampled_best_image[k] , best_rewards=resampled_best_rewards[k], best_latents=resampled_best_latents[k]
                        )
                        

                best_index = min(range(len(resampled_best_rewards)), key=lambda i: resampled_best_rewards[i]['total'])
                best_seed_rewards = resampled_best_rewards[best_index]
                best_seed_image = resampled_best_image_pil[best_index]
        

            if i == 0:
                total_best_rewards = {k: 0.0 for k in best_seed_rewards.keys()}
                total_init_rewards = {k: 0.0 for k in best_seed_rewards.keys()}
            for k in best_seed_rewards.keys():
                total_best_rewards[k] += best_seed_rewards[k]
                if not resample:
                    total_init_rewards[k] += best_seed_init_rewards[k]
            best_seed_image.save(f"{save_dir}/{best_image_name}_seeds_len_{len(seeds)}.png")
            if not resample:
                best_seed_init_image.save(f"{save_dir}/{init_image_name}_seeds_len_{len(seeds)}.png")
            if not resample:
                logging.info(f"Initial rewards: {best_seed_init_rewards}")
            logging.info(f"Best rewards: {best_seed_rewards}")
        for k in total_best_rewards.keys():
            total_best_rewards[k] /= len(prompts)
            if not resample:
                total_init_rewards[k] /= len(prompts)

        # save results to directory
        with open(f"{args.save_dir}/example-prompts/{settings}/results.txt", "w") as f:
            f.write(
                f"Mean initial all rewards: {total_init_rewards}\n"
                f"Mean best all rewards: {total_best_rewards}\n"
            )
    elif args.task == "t2i-compbench":
        prompt_list_file = f"../T2I-CompBench/examples/dataset/{args.prompt}.txt"
        fo = open(prompt_list_file, "r")
        prompts = fo.readlines()
        fo.close()
        os.makedirs(f"{args.save_dir}/{args.task}/{settings}/samples", exist_ok=True)
        for i, prompt in tqdm(enumerate(prompts)):
            # Get new latents and optimizer
            init_latents = torch.randn(shape, device=device, dtype=dtype)
            latents = torch.nn.Parameter(init_latents, requires_grad=enable_grad)
            optimizer = get_optimizer(args.optim, latents, args.lr, args.nesterov)

            prompt = prompt.strip()
            init_image, best_image, init_rewards, best_rewards = trainer.train(
                latents, prompt, optimizer, None, multi_apply_fn
            )
            if i == 0:
                total_best_rewards = {k: 0.0 for k in best_rewards.keys()}
                total_init_rewards = {k: 0.0 for k in best_rewards.keys()}
            for k in best_rewards.keys():
                total_best_rewards[k] += best_rewards[k]
                total_init_rewards[k] += init_rewards[k]
            name = f"{prompt}_{i:06d}.png"
            best_image.save(f"{args.save_dir}/{args.task}/{settings}/samples/{name}")
            logging.info(f"Initial rewards: {init_rewards}")
            logging.info(f"Best rewards: {best_rewards}")
        for k in total_best_rewards.keys():
            total_best_rewards[k] /= len(prompts)
            total_init_rewards[k] /= len(prompts)
    elif args.task == "parti-prompts":
        parti_dataset = load_dataset("nateraw/parti-prompts", split="train")
        total_reward_diff = 0.0
        total_best_reward = 0.0
        total_init_reward = 0.0
        total_improved_samples = 0
        for index, sample in enumerate(parti_dataset):
            # Get new latents and optimizer
            init_latents = torch.randn(shape, device=device, dtype=dtype)
            latents = torch.nn.Parameter(init_latents, requires_grad=enable_grad)
            optimizer = get_optimizer(args.optim, latents, args.lr, args.nesterov)
            
            os.makedirs(
                f"{args.save_dir}/{args.task}/{settings}/{index}", exist_ok=True
            )
            prompt = sample["Prompt"]
            init_image, best_image, init_rewards, best_rewards = trainer.train(
                latents, prompt, optimizer, multi_apply_fn
            )
            best_image.save(
                f"{args.save_dir}/{args.task}/{settings}/{index}/best_image.png"
            )
            open(
                f"{args.save_dir}/{args.task}/{settings}/{index}/prompt.txt", "w"
            ).write(
                f"{prompt} \n Initial Rewards: {init_rewards} \n Best Rewards: {best_rewards}"
            )
            logging.info(f"Initial rewards: {init_rewards}")
            logging.info(f"Best rewards: {best_rewards}")
            initial_reward = init_rewards[args.benchmark_reward]
            best_reward = best_rewards[args.benchmark_reward]
            total_reward_diff += best_reward - initial_reward
            total_best_reward += best_reward
            total_init_reward += initial_reward
            if best_reward < initial_reward:
                total_improved_samples += 1
            if index == 0:
                total_best_rewards = {k: 0.0 for k in best_rewards.keys()}
                total_init_rewards = {k: 0.0 for k in init_rewards.keys()}
            for k in best_rewards.keys():
                total_best_rewards[k] += best_rewards[k]
                total_init_rewards[k] += init_rewards[k]
        improvement_percentage = total_improved_samples / parti_dataset.num_rows
        mean_best_reward = total_best_reward / parti_dataset.num_rows
        mean_init_reward = total_init_reward / parti_dataset.num_rows
        mean_reward_diff = total_reward_diff / parti_dataset.num_rows
        logging.info(
            f"Improvement percentage: {improvement_percentage:.4f}, "
            f"mean initial reward: {mean_init_reward:.4f}, "
            f"mean best reward: {mean_best_reward:.4f}, "
            f"mean reward diff: {mean_reward_diff:.4f}"
        )
        for k in total_best_rewards.keys():
            total_best_rewards[k] /= len(parti_dataset)
            total_init_rewards[k] /= len(parti_dataset)
        # save results
        os.makedirs(f"{args.save_dir}/parti-prompts/{settings}", exist_ok=True)
        with open(f"{args.save_dir}/parti-prompts/{settings}/results.txt", "w") as f:
            f.write(
                f"Mean improvement: {improvement_percentage:.4f}, "
                f"mean initial reward: {mean_init_reward:.4f}, "
                f"mean best reward: {mean_best_reward:.4f}, "
                f"mean reward diff: {mean_reward_diff:.4f}\n"
                f"Mean initial all rewards: {total_init_rewards}\n"
                f"Mean best all rewards: {total_best_rewards}"
            )
    elif args.task == "geneval":
        prompt_list_file = "../geneval/prompts/evaluation_metadata.jsonl"
        with open(prompt_list_file) as fp:
            metadatas = [json.loads(line) for line in fp]
        outdir = f"{args.save_dir}/{args.task}/{settings}"
        for index, metadata in enumerate(metadatas):
            # Get new latents and optimizer
            init_latents = torch.randn(shape, device=device, dtype=dtype)
            latents = torch.nn.Parameter(init_latents, requires_grad=True)
            optimizer = get_optimizer(args.optim, latents, args.lr, args.nesterov)

            prompt = metadata["prompt"]
            init_image, best_image, init_rewards, best_rewards = trainer.train(
                latents, prompt, optimizer, None, multi_apply_fn
            )
            logging.info(f"Initial rewards: {init_rewards}")
            logging.info(f"Best rewards: {best_rewards}")
            outpath = f"{outdir}/{index:0>5}"
            os.makedirs(f"{outpath}/samples", exist_ok=True)
            with open(f"{outpath}/metadata.jsonl", "w") as fp:
                json.dump(metadata, fp)
            best_image.save(f"{outpath}/samples/{args.seed:05}.png")
            if i == 0:
                total_best_rewards = {k: 0.0 for k in best_rewards.keys()}
                total_init_rewards = {k: 0.0 for k in best_rewards.keys()}
            for k in best_rewards.keys():
                total_best_rewards[k] += best_rewards[k]
                total_init_rewards[k] += init_rewards[k]
        for k in total_best_rewards.keys():
            total_best_rewards[k] /= len(parti_dataset)
            total_init_rewards[k] /= len(parti_dataset)
    else:
        raise ValueError(f"Unknown task {args.task}")
    # log total rewards
    logging.info(f"Mean initial rewards: {total_init_rewards}")
    logging.info(f"Mean best rewards: {total_best_rewards}")


if __name__ == "__main__":
    args = parse_args()
    main(args)
