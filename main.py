import argparse as parse
from src.data import ECGDataset
import torch
import src.noise 
import src.data 
from src.DAE import ECG_DAE, ACTIVATIONS
from src.utils import train, plot_test_sample
from src.search import sample_configs, best_configuration, load_results
import numpy as np
import pandas as pd


def main():

    # On cuda
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    # Create arguments
    arguments = parse.ArgumentParser() # Creating the arguments

    arguments.add_argument('-vrs',default=100,type=int,help="100 for small data, 500 for bigger data")
    arguments.add_argument('-epochs',default=20,type=int) # How many epochs
    arguments.add_argument("-lr",default=0.001,type=float)
    arguments.add_argument("-optimizer",choices=['sgd','adam'],type=str,default='sgd')
    arguments.add_argument("-activation",choices=list(ACTIVATIONS),type=str,default='tanh')
    arguments.add_argument("-pooling",choices=['avg','max'],type=str,default='avg')
    arguments.add_argument("-layers",default=2,type=int)
    arguments.add_argument("-batch_size",default=256,type=int)
    arguments.add_argument('-mode',choices=['search','try','best'],default='search')
    arguments.add_argument('-n_configs',default=100,type=int,help='number of configurations of the random search')
    arguments.add_argument('-seed',default=42,type=int)
    arguments.add_argument('-dry_run',action='store_true',help='print the random search configurations without training')

    arguments.add_argument('-resume',action='store_true',help='continue the random search after the configurations already saved (same -seed and -n_configs)')

    opt = arguments.parse_args()
    results_path = f'results/{opt.vrs}/RandomSearch_Results.csv'

    if opt.mode == 'search' :
        configs = sample_configs(opt.n_configs,seed=opt.seed)
        if opt.dry_run :
            print(pd.DataFrame(configs).to_string())
            return

    torch.manual_seed(opt.seed) # Reproductibility
    np.random.seed(opt.seed)

    # Build dataset
    src.data.main()

    # Loading Dataset
    dataset = ECGDataset(vrs=opt.vrs)
    X_val, y_val = dataset.val_X, dataset.val_y
    X_test,y_test = dataset.test_X, dataset.test_y
    X_val = X_val.view(-1, 12, 1000).to(device)
    y_val = y_val.view(-1, 12, 1000).to(device)
    X_test = X_test.view(-1, 12, 1000).to(device)
    y_test = y_test.view(-1, 12, 1000).to(device)
    print(opt.mode)

    if opt.mode == 'try' : # Don't shuffle for reproductibility
    
        train(dataset=dataset,X_val=X_val,y_val=y_val,X_test=X_test,y_test=y_test,
          nb_epochs=opt.epochs,batch_size=opt.batch_size,optimizer=opt.optimizer,lr=opt.lr,
          layers=opt.layers,activation=opt.activation,pooling=opt.pooling,vrs='100',device=device,mode = opt.mode)
    
    # Cutsom gridsearch mode
    if opt.mode == 'search' :

        print('RandomSearch Mode !')

        #results
        results = load_results(results_path,configs) if opt.resume else []
        print(f"{len(results)} configurations already done")

        for i, params in enumerate(configs[len(results):],start=len(results)):
            print(f"\n>>> Try {i+1}/{len(configs)} with : {params}")

            loss,snr = train(dataset=dataset,X_val=X_val,y_val=y_val,X_test=X_test,y_test=y_test,
                nb_epochs=params['epochs'],
                lr=params['lr'],
                batch_size=params['batch_size'],
                optimizer=params['optimizer'],
                layers=params['nb_layers'],
                activation=params['activation'],
                pooling=params['pooling'],
                vrs=opt.vrs,
                device=device,
                mode= opt.mode)
            

            # adding parameters and scores to list to create df
            result_entry = params.copy()  
            result_entry['MSE'] = loss
            result_entry['SNR_dB'] = snr
            results.append(result_entry)
            # Saved after each configuration, so an interruption loses nothing
            pd.DataFrame(results).to_csv(results_path, index=False)
            print('Validation loss : {:.8f} | Denoisy SNR level : {:.8f}'.format(loss,snr) )

        # Convertit en DataFrame
        df_results = pd.DataFrame(results)
        print("RandomSearch finished !")

        best_config = best_configuration(df_results)
        best_lr = best_config['lr']
        best_epochs = best_config['epochs']
        best_batch_size = best_config['batch_size']
        best_optimizer = best_config['optimizer']
        best_nb_layers = best_config['nb_layers']
        best_activation = best_config['activation']
        best_pooling = best_config['pooling']

        train(dataset=dataset,X_val=X_val,y_val=y_val,X_test=X_test,y_test=y_test,
              nb_epochs=best_epochs,batch_size=best_batch_size,optimizer=best_optimizer,
              lr=best_lr,layers=best_nb_layers,activation=best_activation,pooling=best_pooling,
              vrs=opt.vrs,device=device,mode='best')

        print("Best Model Saved !")
        
    if opt.mode == 'best' :

        df_results = pd.read_csv(results_path)

        best_config = best_configuration(df_results)
        best_lr = best_config['lr']
        best_epochs = best_config['epochs']
        best_batch_size = best_config['batch_size']
        best_optimizer = best_config['optimizer']
        best_nb_layers = best_config['nb_layers']
        best_activation = best_config['activation']
        best_pooling = best_config['pooling']
        best_mse = best_config['MSE']
        print("Best hyperparameters:")
        print(f"Learning Rate: {best_lr}")
        print(f"Epochs: {best_epochs}")
        print(f"Batch size: {best_batch_size}")
        print(f"Optimizer: {best_optimizer}")
        print(f"Nb Layers: {best_nb_layers}")
        print(f"Activation: {best_activation}")
        print(f"Pooling: {best_pooling}")

        print("Best MSE : ",best_mse)
        print("Best SNR : ", best_config['SNR_dB'])

        # Load the model
        model = ECG_DAE(input=(best_batch_size,12,1000 if opt.vrs == '100' else 5000),
                        nb_layers=best_nb_layers,
                        activation_type=best_activation,
                        pooling_type=best_pooling,mode='try').to(device)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.load_state_dict(torch.load(f"results/{opt.vrs}/best_modelweights.pth", map_location=device,weights_only=True))
        model.eval()  # Met le modèle en mode évaluation
        

        # Copie des données de test
        y_test_bw = y_test[0].clone().detach().cpu().numpy().flatten()
        y_test_pli = y_test[0].clone().detach().cpu().numpy().flatten()
        y_test_ema = y_test[0].clone().detach().cpu().numpy().flatten()
        y_test_emg = y_test[0].clone().detach().cpu().numpy().flatten()
        y_test_gauss = y_test[0].clone().detach().cpu().numpy().flatten()


        # Calcul de la puissance du signal
        signal_power = np.mean(y_test[0].detach().cpu().numpy().flatten() ** 2)


        # Calcul de la puissance du bruit
        noise_power = signal_power / (10**(5 / 10))
        

        # Ajout de bruit aux signaux
        y_test_bw += src.noise.get_BW_noise(y_test_bw, noise_power)
        y_test_pli += src.noise.get_PLI_noise(y_test_pli, noise_power)
        y_test_emg += src.noise.get_EMG_noise(y_test_emg, noise_power)
        y_test_ema += src.noise.get_EMA_noise(y_test_ema, noise_power)
        y_test_gauss += src.noise.get_white_gaussian_noise(y_test_gauss, noise_power)
        
        y_test_bw = torch.tensor(y_test_bw).view(1,12,1000).to(device)
        y_test_pli = torch.tensor(y_test_pli).view(1,12,1000).to(device)
        y_test_emg = torch.tensor(y_test_emg).view(1,12,1000).to(device)
        y_test_ema = torch.tensor(y_test_ema).view(1,12,1000).to(device)
        y_test_gauss = torch.tensor(y_test_gauss).view(1,12,1000).to(device)
        
        
        y_pred_bw = model(y_test_bw)
        y_pred_ema = model(y_test_ema)
        y_pred_gauss = model(y_test_gauss)
        y_pred_pli = model(y_test_pli)  
        y_pred_emg = model(y_test_emg)


        # SNR : signal propre / erreur résiduelle (prédiction - signal propre)
        y_ref = y_test[0].detach().cpu().numpy().flatten()
        snr_bw = src.noise.calculate_snr(y_ref, y_pred_bw.detach().cpu().numpy().flatten() - y_ref)
        snr_pli = src.noise.calculate_snr(y_ref, y_pred_pli.detach().cpu().numpy().flatten() - y_ref)
        snr_ema = src.noise.calculate_snr(y_ref, y_pred_ema.detach().cpu().numpy().flatten() - y_ref)
        snr_emg = src.noise.calculate_snr(y_ref, y_pred_emg.detach().cpu().numpy().flatten() - y_ref)
        snr_gauss = src.noise.calculate_snr(y_ref, y_pred_gauss.detach().cpu().numpy().flatten() - y_ref)

        plot_test_sample(model,X_test,y_test,opt.vrs)

        # Two graphs per type of noise : original vs denoised and noisy vs denoised
        for code, noise_name, x_noisy, y_pred, snr in (('BW','baseline wander',y_test_bw,y_pred_bw,snr_bw),
                                                       ('PLI','power line interference',y_test_pli,y_pred_pli,snr_pli),
                                                       ('EMA','motion artifacts',y_test_ema,y_pred_ema,snr_ema),
                                                       ('EMG','muscle noise',y_test_emg,y_pred_emg,snr_emg),
                                                       ('Gaussian','white Gaussian noise',y_test_gauss,y_pred_gauss,snr_gauss)):
            print(f"SNR after denoising - {noise_name} : {snr:.1f} dB")
            for signal, label in ((y_ref.reshape(12,-1),'Original'),
                                  (x_noisy[0].cpu().numpy(),'Noisy')):
                src.noise.plot_signal(signal.T,
                            y_pred[0].detach().cpu().numpy().T,
                            name = f'results/{opt.vrs}/{label.lower()}_vs_denoised_{code}',
                            label = label,
                            title = f'{label} vs denoised ECG - {noise_name}')

        # Summary figure of the README : the 5 types of noise mixed, as in the dataset
        x_mixed = src.noise.apply_noises(y_ref,snr_dB=5).astype(np.float32)
        y_pred_mixed = model(torch.tensor(x_mixed).view(1,12,1000).to(device))[0].detach().cpu().numpy()
        print(f"SNR after denoising - all noises mixed : {src.noise.calculate_snr(y_ref, y_pred_mixed.flatten() - y_ref):.1f} dB")
        src.noise.plot_comparison(y_ref.reshape(12,-1).T,
                                  x_mixed.reshape(12,-1).T,
                                  y_pred_mixed.T,
                                  name = f'results/{opt.vrs}/denoised_vs_original_and_noisy',
                                  title = 'Denoised ECG compared with the original and noisy signals')

if __name__ == '__main__':
    main()