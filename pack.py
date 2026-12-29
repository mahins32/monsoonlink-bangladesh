from monsoonlink import fields, table as T
if __name__ == "__main__":
    s = fields.pack()
    print({y: int(s[T.rows_of(y)].sum()) for y in T.YEARS}, "images out of", T.SEASON, "per monsoon")
