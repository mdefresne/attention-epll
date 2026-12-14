cd Data_raw

# downloading RRN sudokus
wget https://www.dropbox.com/s/rp3hbjs91xiqdgc/sudoku-hard.zip
unzip sudoku-hard.zip
rm -f sudoku-hard.zip

# downloading 1of many sudokus
mkdir -p one_of_many
cd one_of_many
wget --no-check-certificate 'https://docs.google.com/uc?export=download&id=12ddIWaL_Xha-Py1ocOg11928Ci9p_8lz' -O sudoku_9_dev_e.pkl
wget --no-check-certificate 'https://docs.google.com/uc?export=download&id=1UoIfHdyTSo2_f5i4HYDS4Htacdq8r_-g' -O sudoku_9_test_e_big_amb.pkl
wget --no-check-certificate 'https://docs.google.com/uc?export=download&id=1vtR0e-FKqy7XJScxye72D4SbD2jdUOrz' -O sudoku_9_test_e_big_unique.pkl
wget --no-check-certificate 'https://docs.google.com/uc?export=download&id=1Wx5A199avh-UqzKn0lGAnAP7fhj9eTjp' -O sudoku_9_val_e_big_unique.pkl
wget --no-check-certificate 'https://docs.google.com/uc?export=download&id=14-IZVopBiMZpXG3YEUkMNJWkxFSCTM1a' -O sudoku_9_train_e.pkl
wget --no-check-certificate 'https://docs.google.com/uc?export=download&id=12VycMN40HrNtVpxdiFcsyLaRzEX-PpS2' -O sudoku_9_val_e_big_unique.pkl
cd ..

# downloading the SATNet visual Sudoku data set

wget -c powei.tw/sudoku.zip
unzip sudoku.zip
rm -f sudoku.zip
mv sudoku sudoku_satnet

# downloading the Futoshiki data set (104MB)
mkdir -p futoshiki
wget -O futoshiki/futoshi.pkl 'https://github.com/mdefresne/emmental_pll/raw/refs/heads/main/Futoshiki/databases/futoshi.pkl'

# downloading the ViSudo-PC data set (Augustine et al., NeSy 2022), for the incorrect
# grids of Sudoku (--noise, --negatives; see SudokuProblem.incorrect_grids).
mkdir -p ViSudo-PC
cd ViSudo-PC
VISUDO=https://linqs-data.soe.ucsc.edu/public/datasets/ViSudo-PC/v01

# The 9x9 MNIST archive is 4GB, and ~50GB fully uncompressed, so only the two training
# sizes used here are extracted (all 11 splits of each): drop the patterns to get it all.
wget -c "$VISUDO/ViSudo-PC_dimension::9_datasets::mnist_strategy::simple.zip" -O visudo_9x9.zip
unzip -q visudo_9x9.zip '*numTrain::00050*overlap::0.00*' '*numTrain::00100*overlap::0.00*'
mv 'tmp/ViSudo-PC/ViSudo-PC_dimension::9_datasets::mnist_strategy::simple' mnist_9x9
rm -rf tmp visudo_9x9.zip
cd ..
