def split(df, r=0.8):
    n = int(len(df)*r)
    return df.iloc[:n], df.iloc[n:]