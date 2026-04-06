import pandas as pd


df = pd.read_csv("superlig_model_ready.csv")
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values(by='Date')

def get_points(result, is_home):
    if result == 'H': return 3 if is_home else 0
    if result == 'A': return 0 if is_home else 3
    return 1 

df['Home_Pts'] = df.apply(lambda row: get_points(row['FTR'], True), axis=1)
df['Away_Pts'] = df.apply(lambda row: get_points(row['FTR'], False), axis=1)

def compute_advanced_stats(group, p_cols, n=5):
    return group[p_cols].shift(1).rolling(window=n, min_periods=n).mean()

stats_cols = ['FTHG', 'FTAG', 'HST', 'AST', 'Home_Pts', 'Away_Pts']

home_stats = df.groupby('HomeTeam').apply(lambda x: compute_advanced_stats(x, stats_cols))
away_stats = df.groupby('AwayTeam').apply(lambda x: compute_advanced_stats(x, stats_cols))

new_col_names = ['F_HG', 'F_AG', 'F_HST', 'F_AST', 'F_HPts', 'F_APts']
df[new_col_names] = home_stats.values

df['Home_Attack_Eff'] = df['F_HG'] / (df['F_HST'] + 0.1) 
df['Away_Attack_Eff'] = df['F_AG'] / (df['F_AST'] + 0.1)

df['Form_Diff'] = df['F_HPts'] - df['F_APts']

df_final = df.dropna()
df_final.to_csv("superlig_final_features.csv", index=False)

print("Gelişmiş özellikler eklendi! Yeni dosya: superlig_final_features.csv")