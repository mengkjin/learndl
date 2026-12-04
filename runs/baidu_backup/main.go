// Command baidu_backup bridges the installed backup worker and Baidu's official SDK.
package main

import (
	"archive/zip"
	"context"
	"crypto/sha256"
	"encoding"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"github.com/baidu-netdisk/baidu-drive-sdk-go/baidudriver/api"
	"github.com/baidu-netdisk/baidu-drive-sdk-go/baidudriver/auth"
)

type store string

func (s store) Load(ctx context.Context, key string) (*auth.Credential, error) {
	file, err := os.Open(string(s))
	if os.IsNotExist(err) {
		return nil, auth.ErrCredentialNotFound
	}
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0077 != 0 {
		return nil, errors.New("unsafe OAuth credential file")
	}
	var credential auth.Credential
	err = json.NewDecoder(io.LimitReader(file, 65536)).Decode(&credential)
	return &credential, err
}

func (s store) Save(ctx context.Context, key string, credential *auth.Credential) error {
	file, err := os.CreateTemp(filepath.Dir(string(s)), ".oauth-")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	err = json.NewEncoder(file).Encode(credential)
	if err == nil {
		err = file.Sync()
	}
	closeErr := file.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(file.Name(), string(s))
}

func (s store) Delete(ctx context.Context, key string) error {
	return os.Remove(string(s))
}

type request struct {
	Op       string
	Path     string
	Local    string
	Size     int64
	Offset   int64
	Part     int
	IDs      []int64
	Blocks   []string
	UploadID string
	Start    int
	Member   string
	Hash     string
}

func appendHash(r request) (map[string]string, error) {
	archive, err := zip.OpenReader(r.Local)
	if err != nil {
		return nil, err
	}
	defer archive.Close()
	member, err := archive.Open(r.Member)
	if err != nil {
		return nil, err
	}
	defer member.Close()
	hash := sha256.New()
	if r.Hash != "" {
		state, err := base64.StdEncoding.DecodeString(r.Hash)
		if err != nil {
			return nil, err
		}
		if err := hash.(encoding.BinaryUnmarshaler).UnmarshalBinary(state); err != nil {
			return nil, err
		}
	}
	n, err := io.Copy(hash, io.LimitReader(member, r.Size+1))
	if err != nil || n != r.Size {
		return nil, errors.New("invalid archive segment")
	}
	state, err := hash.(encoding.BinaryMarshaler).MarshalBinary()
	return map[string]string{"state": base64.StdEncoding.EncodeToString(state), "sha256": hex.EncodeToString(hash.Sum(nil))}, err
}

func call(ctx context.Context, client *api.Client, r request) (any, error) {
	switch r.Op {
	case "quota":
		return client.Nas.Quota(ctx, nil)
	case "list":
		return client.File.List(ctx, &api.ListParams{Dir: r.Path, Start: api.Ptr(r.Start), Limit: api.Ptr(100)})
	case "mkdir":
		return client.FileManager.Mkdir(ctx, &api.MkdirParams{Path: r.Path, Rtype: api.Ptr(0)})
	case "meta":
		return client.Download.Meta(ctx, &api.MetaParams{FsIDs: r.IDs})
	case "precreate":
		return client.Upload.Precreate(ctx, &api.PrecreateParams{Path: r.Path, Size: r.Size, BlockList: r.Blocks})
	case "slice":
		file, err := os.Open(r.Local)
		if err != nil {
			return nil, err
		}
		defer file.Close()
		return client.Upload.SliceUpload(ctx, &api.SliceUploadParams{
			Path: r.Path, UploadID: r.UploadID, PartSeq: r.Part, File: io.NewSectionReader(file, r.Offset, r.Size),
		})
	case "create":
		return client.Upload.CreateFile(ctx, &api.CreateFileParams{
			Path: r.Path, Size: r.Size, UploadID: r.UploadID, BlockList: r.Blocks,
		})
	case "read":
		meta, err := client.Download.Meta(ctx, &api.MetaParams{FsIDs: r.IDs, Extra: api.Ptr(1)})
		if err != nil {
			return nil, err
		}
		if len(meta.List) != 1 || meta.List[0].FsID != r.IDs[0] {
			return nil, errors.New("unexpected download metadata")
		}
		body, _, err := client.Download.Download(ctx, &api.DownloadParams{Dlink: meta.List[0].Dlink})
		if err != nil {
			return nil, err
		}
		defer body.Close()
		count, err := io.Copy(os.Stdout, io.LimitReader(body, r.Size+1))
		if err != nil || count != r.Size {
			return nil, errors.New("download size mismatch")
		}
		return nil, nil
	}
	return nil, errors.New("unknown SDK operation")
}

func run() error {
	if len(os.Args) < 2 {
		return errors.New("credential path required")
	}
	credentials := store(os.Args[1])
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()
	if len(os.Args) == 3 && os.Args[2] == "authorize" {
		session, err := auth.Begin(ctx, auth.Config{
			AppKey: os.Getenv("BAIDU_APP_KEY"), SecretKey: os.Getenv("BAIDU_SECRET_KEY"),
			RedirectURI: os.Getenv("BAIDU_REDIRECT_URI"), Store: credentials,
		})
		if err != nil {
			return err
		}
		if session.AuthorizationURL != "" {
			fmt.Fprintln(os.Stderr, session.AuthorizationURL)
		}
		result, err := session.Wait(ctx)
		if err != nil {
			return err
		}
		fmt.Fprintln(os.Stdout, result.Credential.ExpiresAt.Format(time.RFC3339))
		return nil
	}
	var r request
	if err := json.NewDecoder(os.Stdin).Decode(&r); err != nil {
		return err
	}
	if r.Op == "hash" {
		result, err := appendHash(r)
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(result)
	}
	token, err := credentials.Load(ctx, "")
	if err != nil || time.Until(token.ExpiresAt) < time.Minute {
		return errors.New("authorization_required")
	}
	if r.Op == "credential" {
		return json.NewEncoder(os.Stdout).Encode(map[string]any{
			"expires": token.ExpiresAt, "paths": token.AuthorizedPaths,
		})
	}
	options := []api.Option{api.WithAccessToken(token.AccessToken)}
	if r.Op == "read" {
		readCtx, stop := context.WithTimeout(context.Background(), 2*time.Hour)
		defer stop()
		ctx = readCtx
		options = append(options, api.WithHTTPClient(&http.Client{Timeout: 2 * time.Hour}))
	}
	client := api.NewClient(options...)
	result, err := call(ctx, client, r)
	if err != nil || r.Op == "read" {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(result)
}

func main() {
	if err := run(); err != nil {
		var remote *api.APIError
		switch {
		case errors.As(err, &remote):
			fmt.Fprintf(os.Stderr, "Baidu errno=%d\n", remote.Errno)
		case err.Error() == "authorization_required":
			fmt.Fprintln(os.Stderr, err)
		default:
			fmt.Fprintln(os.Stderr, "Baidu SDK operation failed")
		}
		os.Exit(1)
	}
}
