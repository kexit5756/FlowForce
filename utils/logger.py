import csv
import math
import os
import time


class TrainingLogger(object):
    def __init__(self, log_path, csv_path=None):
        self.log_path = log_path
        self.csv_path = csv_path
        self._init_files()

    def _init_files(self):
        log_dir = os.path.dirname(self.log_path)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir)
        with open(self.log_path, 'a'):
            pass

        if self.csv_path is not None:
            csv_dir = os.path.dirname(self.csv_path)
            if csv_dir and not os.path.exists(csv_dir):
                os.makedirs(csv_dir)
            if not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0:
                with open(self.csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'epoch',
                        'epoch_time_sec',
                        'train_u_loss',
                        'train_v_loss',
                        'test_u_loss',
                        'test_v_loss',
                        'nrmse',
                        'r2',
                        'nrmse_sess_mean',
                        'nrmse_sess_std',
                        'r2_sess_mean',
                        'r2_sess_std',
                    ])

    def log_line(self, message):
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        line = '[{}] {}'.format(timestamp, message)
        print(line, flush=True)
        with open(self.log_path, 'a') as f:
            f.write(line + '\n')

    def log_progress(self, epoch, epoch_fraction, step, total_steps, loss_u, loss_v, elapsed_sec):
        self.log_line(
            'Epoch {:d} | Progress {:.2f} ep | Step {:d}/{:d} | Train U loss: {:.4f} | '
            'Train V Loss: {:.4f} | Elapsed(min): {:.2f}'.format(
                epoch,
                epoch_fraction,
                step,
                total_steps,
                loss_u,
                loss_v,
                elapsed_sec / 60.0,
            )
        )

    def log_epoch_summary(
        self,
        epoch,
        epoch_time_sec,
        loss_u_train,
        loss_v_train,
        loss_u_test,
        loss_v_test,
        nrmse_test,
        nrmse_filewise_test,
        r2_test,
        r2_filewise_test,
        np_module,
        nrmse_sess_mean,
        nrmse_sess_std,
        r2_sess_mean,
        r2_sess_std,
    ):
        self.log_line(
            'Epoch {:d} | Train U loss: {:.4f} | Train V Loss: {:.4f} | Test U loss: {:.4f} | '
            'Test V Loss: {:.4f} | NRMSE(%): {:.2f} | R2(%): {:.2f} | '
            'NRMSE(sess mean±std): {:.2f}±{:.2f} | R2(sess mean±std): {:.2f}±{:.2f}'.format(
                epoch,
                loss_u_train,
                loss_v_train,
                loss_u_test,
                loss_v_test,
                nrmse_test,
                r2_test,
                nrmse_sess_mean,
                nrmse_sess_std,
                r2_sess_mean,
                r2_sess_std,
            )
        )
        self.log_line('Test action-wise NRMSE(%): {}'.format(np_module.array2string(nrmse_filewise_test, precision=2, separator=', ')))
        self.log_line('Test action-wise R2(%): {}'.format(np_module.array2string(r2_filewise_test, precision=2, separator=', ')))
        self.log_line('Epoch {:d} finished in {:.2f} min'.format(epoch, epoch_time_sec / 60.0))

        if self.csv_path is not None:
            with open(self.csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch,
                    '{:.4f}'.format(epoch_time_sec),
                    '{:.6f}'.format(loss_u_train),
                    '{:.6f}'.format(loss_v_train),
                    '{:.6f}'.format(loss_u_test),
                    '{:.6f}'.format(loss_v_test),
                    '{:.4f}'.format(nrmse_test),
                    '{:.4f}'.format(r2_test),
                    '{:.4f}'.format(nrmse_sess_mean),
                    '{:.4f}'.format(nrmse_sess_std),
                    '{:.4f}'.format(r2_sess_mean),
                    '{:.4f}'.format(r2_sess_std),
                ])


def resolve_log_paths(model_path, log_path=None, csv_path=None):
    if log_path is None:
        base_dir = model_path
        if os.path.basename(os.path.normpath(model_path)) == 'checkpoints':
            base_dir = os.path.dirname(os.path.normpath(model_path))
        log_path = os.path.join(base_dir, 'training.log')
    if csv_path is None:
        csv_path = os.path.splitext(log_path)[0] + '.csv'
    return log_path, csv_path


def progress_interval_steps(total_steps, epoch_fraction):
    if epoch_fraction <= 0:
        return total_steps
    return max(1, int(math.ceil(total_steps * epoch_fraction)))
